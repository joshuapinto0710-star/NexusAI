# Controlled First Real-World Evaluation Protocol

This protocol describes one small, deliberately authorized run of the actual
NexusAI research workflow, followed by separate human claim alignment and
offline evaluation. It does not report benchmark results. Run the capture
steps only after the project owner approves provider use, cost exposure, data
handling, and reviewer access.

## What this pilot can establish

The pilot can establish that a small set of real production workflow outputs
were captured, reviewed, and passed through the current evaluation pipeline.
It is a process check and a small descriptive sample, not a statistically
reliable estimate of general system performance. It cannot establish
reproducibility from hashes alone, capture raw search-provider responses, or
score report citations against claims. The current aligned evaluator explicitly
reports citation alignment as `not_implemented`.

The evaluator's claim-status metrics use the existing benchmark labels after
alignment. Missing expected predictions remain `no_prediction`; no status is
fabricated. Failed, incomplete, exception, or capture-error cases remain
unassessed and make the report incomplete. Ambiguous alignments and unmatched
or duplicate claims needing adjudication can also leave verification metrics
undefined.

For this process pilot, operational acceptance means the raw file validates,
contains exactly the selected cases and questions, and every outcome is
accounted for; it does not require pretending a failed workflow succeeded. A
completed evaluation report must have `complete: true` before it is described
as a complete evaluation. That flag means the pipeline has no outstanding
workflow/alignment/adjudication issues; it is not evidence that the system is
correct, and it does not mean every metric is mathematically defined. Agree on
any numeric quality thresholds before capture and do not choose thresholds
after inspecting results.

## Approval, privacy, and cost controls

Before any live capture, the campaign owner should record approval, operator,
date/time, purpose, selected case indices, configured search provider/model,
iteration limit, provider billing/quota limits, reviewer, adjudicator (if
needed), retention location, and access restrictions in a campaign record
stored beside the artifacts. Do not put credentials, `.env` contents, or
provider tokens in that record.

The production workflow may contact external search providers and, when
configured, Groq. Search may still contact a provider when no LLM is
configured. `max_iterations` limits the research loop but is not a request,
token, or spending cap; providers may receive multiple requests per case.
Configure independent provider quotas or spending limits before proceeding.
No exact charge or request count is promised by this protocol.

Runtime metadata omits credential settings and `.env` contents, and common
credential patterns are redacted from captured error messages. This is not
exhaustive secret detection: arbitrary questions, evidence, source metadata,
URLs, and report text are not comprehensively scanned. Treat raw captures and
alignment artifacts as potentially sensitive research content. Store them in
an access-controlled location, do not commit them, and do not send raw captures
or alignment drafts to reviewers unless explicitly approved.

The benchmark subset and alignment draft contain benchmark case identifiers
and/or labels. Keep them with the campaign owner. Give a claim-alignment
reviewer only the generated `alignment-review.json` template, not the
benchmark, subset, raw capture, alignment draft, or source repository. The
template omits case IDs, questions, expected statuses, evidence, URLs, citation
labels, and evidence relations, but necessarily shows expected claim text.
This is data minimization, not an access-control boundary; expected claim text
can itself reveal information, and reviewers must not independently access
ground truth before alignment is finalized. Use an independent reviewer who
has not seen the labels. If unmatched claims need expected-status adjudication,
use a separate qualified adjudicator and document that later adjudication as a
distinct activity.

## Pilot selection and file layout

Use four cases for the initial pilot, selected by the campaign owner to cover
different research/evidence challenges. The commands below select benchmark
case indices `0`, `1`, `3`, and `4` in the current frozen file. Change the
indices only before the run, document why, and keep the subset private. The
subset is a new campaign input; it does not edit `evaluation/test-cases.json`.
A small pilot limits initial provider exposure and makes the complete
capture-to-report process reviewable before expanding to all ten cases.

Run all commands from the repository root in the same PowerShell session.
Use a new campaign ID and directory for every capture. Never reuse or
overwrite an earlier campaign's files.

```powershell
Set-Location (Resolve-Path .)
$ProjectRoot = (Get-Location).Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Project virtual-environment Python not found." }

$CampaignId = "pilot-$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'))-$([guid]::NewGuid().ToString('N').Substring(0,8))"
$CampaignRoot = Join-Path $ProjectRoot "artifacts\real-world-evaluation\$CampaignId"
if (Test-Path -LiteralPath $CampaignRoot) { throw "Campaign directory already exists." }
New-Item -ItemType Directory -Path $CampaignRoot | Out-Null

$BenchmarkPath = Join-Path $ProjectRoot "evaluation\test-cases.json"
$SubsetPath = Join-Path $CampaignRoot "benchmark-subset.json"
$RawPath = Join-Path $CampaignRoot "raw-capture.json"
$DraftPath = Join-Path $CampaignRoot "alignment-draft.json"
$ReviewPath = Join-Path $CampaignRoot "alignment-review.json"
$FinalPath = Join-Path $CampaignRoot "alignment-final.json"
$ReportPath = Join-Path $CampaignRoot "aligned-evaluation.json"
```

Validate the frozen benchmark before making a subset. This validates inputs;
it does not run research or compute scores.

```powershell
& $Python -c "from evaluation.benchmark import load_benchmark; b=load_benchmark(r'evaluation\test-cases.json'); print(f'Validated schema v{b.schema_version}: {len(b.cases)} cases')"
if ($LASTEXITCODE -ne 0) { throw "Benchmark validation failed." }
```

Create and validate the private pilot subset. This copies only selected
benchmark cases into the campaign directory and does not change the source
benchmark.

```powershell
$PilotIndexes = @(0, 1, 3, 4)
@'
import json
import sys
from pathlib import Path
from evaluation.benchmark import EvaluationBenchmark

source_path, destination_path, *raw_indexes = sys.argv[1:]
source = json.loads(Path(source_path).read_text(encoding="utf-8"))
indexes = [int(value) for value in raw_indexes]
if len(indexes) != 4 or len(set(indexes)) != len(indexes):
    raise ValueError("Choose exactly four distinct benchmark indexes.")
if any(index < 0 or index >= len(source["cases"]) for index in indexes):
    raise IndexError("A selected benchmark index is out of range.")
subset = {
    "schema_version": source["schema_version"],
    "cases": [source["cases"][index] for index in indexes],
}
EvaluationBenchmark.model_validate(subset)
destination = Path(destination_path)
if destination.exists():
    raise FileExistsError(destination)
destination.write_text(
    json.dumps(subset, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print(f"Created private subset with {len(subset['cases'])} validated cases.")
'@ | & $Python - $BenchmarkPath $SubsetPath $PilotIndexes
if ($LASTEXITCODE -ne 0) { throw "Pilot subset creation failed." }
```

The four indices are a starting example, not a permanent sample design. Review
the benchmark privately before capture and predeclare any alternative
selection. Preserve the exact subset file; evaluation hashes the exact bytes
of this file.

## Capture the actual production workflow

There is no raw-capture CLI. This command calls the public `capture_run()`
function, which calls the actual `graph.workflow.run_research()` once per
case. Each production call receives the question, a generated research ID,
and the operational `max_iterations` setting. The benchmark object is used
only to construct `RawCaptureRequest` records containing a case ID and
question; expected claims, labels, evidence relations, and citation
annotations are not passed to production.

The following command is LIVE. Do not run it until approvals and external
provider limits are in place. It may make search-provider and Groq calls.

```powershell
if (Test-Path -LiteralPath $RawPath) { throw "Raw capture already exists; use a new campaign." }
@'
import json
import sys
from pathlib import Path
from evaluation.benchmark import EvaluationBenchmark
from evaluation.raw_capture import RawCaptureRequest, capture_run, write_raw_run

benchmark_path, raw_path, capture_id = sys.argv[1:]
benchmark = EvaluationBenchmark.model_validate_json(
    Path(benchmark_path).read_bytes()
)
requests = [
    RawCaptureRequest(
        case_id=case.case_id,
        research_question=case.research_question,
    )
    for case in benchmark.cases
]
destination = Path(raw_path)
if destination.exists():
    raise FileExistsError(destination)
raw_run = capture_run(requests, capture_id=capture_id, max_iterations=2)
write_raw_run(raw_run, destination)
counts = {}
for case in raw_run.cases:
    counts[case.outcome] = counts.get(case.outcome, 0) + 1
print(json.dumps({"capture_id": raw_run.capture_id, "outcomes": counts}))
'@ | & $Python - $SubsetPath $RawPath $CampaignId
if ($LASTEXITCODE -ne 0) { throw "Raw capture did not complete; preserve any existing campaign files and investigate." }
```

`capture_run()` processes cases sequentially and records per-case exceptions,
failed/incomplete workflow states, and capture errors. It writes the raw file
only after the batch function returns; interrupting the process may lose
in-memory results from earlier cases. If interrupted, do not splice or
fabricate a partial run. Preserve any files already written, investigate, and
start a new capture with a new campaign ID. Do not silently retry or replace
individual failed cases: any retry is a new capture that must be recorded as
such.

The current raw capture format is schema version 3. It preserves merged and
reranked sources in workflow order and records actual provider HTTP attempts
for search and Groq operations, including safe outcome categories, status
codes, durations, retries, and fallbacks. It does not preserve raw provider
responses, prompts, request URLs, headers, or response bodies. Version 2 raw
captures remain readable but have no provider telemetry. It retains original
verification claims, evidence excerpts/statuses, report Markdown and
reference URLs, but does not create claim IDs or infer citation-to-claim
relationships.

Provider telemetry is observational, not proof of response correctness. A
successful request only means the instrumented HTTP request returned without
an HTTP-level failure; the structured operation may still fail during parsing
or validation. Collection statuses are distinct:

- `complete` means the collector finished without recording errors. A
  zero-operation telemetry object is not proof that expected requests occurred.
- `incomplete` means an event could not be recorded or validated; valid partial
  events remain present and the capture is not pilot-ready.
- `unavailable` means no trustworthy telemetry snapshot exists.
- `not_started` means collection did not begin and does not establish that no
  uninstrumented request occurred.

Provider failure and workflow outcome are independent. An HTTP/provider failure
remains recorded as a failed provider outcome even when a deterministic
verification fallback lets the workflow continue; a parsing failure after HTTP
success is recorded as HTTP success plus operation failure. The synchronous
Groq transport records one event per outbound request, including SDK and
application retries, in request order. Events do not identify which retry layer
caused each request. Offline tests do not verify live model support, provider
availability, account quotas, or live response behavior.

**Do not execute the four-case live pilot unless every captured case passes the
telemetry-readiness check.** The check rejects non-v3 captures; missing,
incomplete, unavailable, not-started, or inconsistent telemetry; unknown
provider configuration; zero observed requests; and missing configured
operations. It compares traced Groq stages and executed search queries against
the recorded operations and attempts. Schema v3 completed cases must not claim
complete telemetry with zero operations or attempts. Schema v2 remains
readable as legacy data but is not pilot-ready.

Application logs retain safe stage/failure categories and operation IDs.
HTTPX and httpcore request logging is limited to WARNING to avoid logging full
provider URLs and search queries. Raw provider exception strings are not
returned by workflow logs or API error responses. Review the per-case
`provider_telemetry` before interpreting pilot outcomes.

## Validate and prepare claim alignment

After capture, validate the raw schema and ensure its case IDs and exact
questions match the private subset. This does not call production or compute
scores.

```powershell
@'
import sys
from pathlib import Path
from evaluation.benchmark import EvaluationBenchmark
from evaluation.provider_readiness import validate_pilot_readiness
from evaluation.raw_capture import RawWorkflowRun

subset_path, raw_path = sys.argv[1:]
benchmark = EvaluationBenchmark.model_validate_json(Path(subset_path).read_bytes())
raw = RawWorkflowRun.model_validate_json(Path(raw_path).read_bytes())
expected = {case.case_id: case.research_question for case in benchmark.cases}
actual = {case.case_id: case.research_question for case in raw.cases}
if actual != expected:
    raise ValueError("Raw capture IDs/questions do not exactly match the pilot subset.")
if raw.schema_version != 3:
    raise ValueError("The live pilot requires raw capture schema version 3.")
validate_pilot_readiness(raw)
print(f"Validated raw schema v{raw.schema_version}: {len(raw.cases)} matching cases.")
for case in raw.cases:
    telemetry = case.provider_telemetry
    print(
        f"{case.case_id}: outcome={case.outcome}, "
        f"status={case.workflow_status}, "
        f"research_id_matches={case.execution_metadata.research_id_matches}, "
        f"telemetry={telemetry.collection_status if telemetry else 'not_available'}, "
        f"provider_operations={len(telemetry.operations) if telemetry else 0}, "
        f"provider_attempts={len(telemetry.attempts) if telemetry else 0}"
    )
'@ | & $Python - $SubsetPath $RawPath
if ($LASTEXITCODE -ne 0) { throw "Raw capture validation failed." }
```

The standalone readiness command is also available:

```powershell
.\.venv\Scripts\python.exe -m evaluation.provider_readiness --raw $RawPath
```

It exits unsuccessfully with case-specific, non-content-bearing reasons when
any case fails. The aligned evaluator repeats the check for schema version 3;
scoring still requires finalized human claim alignment and any required
adjudications.

Prepare the separate alignment draft and blinded review template. Guard each
output path to avoid overwriting campaign artifacts.

```powershell
foreach ($PathToCheck in @($DraftPath, $ReviewPath)) {
    if (Test-Path -LiteralPath $PathToCheck) { throw "Alignment output already exists: $PathToCheck" }
}
& $Python -m evaluation.alignment prepare `
  --raw $RawPath `
  --benchmark $SubsetPath `
  --draft $DraftPath `
  --review-template $ReviewPath
if ($LASTEXITCODE -ne 0) { throw "Alignment preparation failed." }
```

Keep the draft private: it contains real case IDs and expected claim IDs. Give
the reviewer only `alignment-review.json`. A reviewer must decide mappings
using claim text and meaning only, with no access to expected statuses,
evidence, source URLs, citation labels, or expected evidence relations. Every
generated claim must be retained as matched, unmatched, ambiguous, or
duplicate; every expected claim must be matched, missing, or unresolved.
Ambiguity must remain unresolved rather than being guessed. Failed,
incomplete, exception, and capture-error cases are `not_assessed`; no
predictions are invented.

Record a nonblank reviewer identity, rationale, and UTC decision time for
every decision in a completed case. Keep duplicate claims in the artifact and
link them to a different generated claim. Do not annotate citation-to-claim
links from report Markdown, verification evidence URLs, or claim source URLs.

The template's case references are deterministic SHA-256-derived opaque
references bound to the alignment ID and actual case ID. The final artifact
maps them back to case IDs. The reference does not provide cryptographic
access control or prevent someone with benchmark access from guessing its
origin.

## Finalize and validate human decisions

Review the template without changing `alignment_id`, `base_artifact_sha256`,
or the opaque case references. Complete all decisions and save it. Finalization
rejects stale artifacts, missing/duplicate references, contradictory
one-to-one mappings, pending decisions, and missing reviewer rationale/time.

```powershell
if (Test-Path -LiteralPath $FinalPath) { throw "Final alignment already exists; use a new revision path." }
& $Python -m evaluation.alignment finalize `
  --draft $DraftPath `
  --review $ReviewPath `
  --output $FinalPath
if ($LASTEXITCODE -ne 0) { throw "Alignment finalization failed." }

& $Python -m evaluation.alignment validate `
  --artifact $FinalPath `
  --raw $RawPath `
  --benchmark $SubsetPath
if ($LASTEXITCODE -ne 0) { throw "Final alignment validation failed." }
```

The artifact records the exact review-input hash and a chained revision hash.
These hashes detect accidental changes but are not digital signatures and do
not prove reviewer identity. Retain the exact benchmark subset, raw capture,
draft, review template as completed, and finalized artifact. Do not overwrite
or discard earlier revisions; use `review-template` and `revise` for a later
correction, recording its reason.

## Optional unmatched-claim adjudication

If completed cases contain unmatched or duplicate generated claims, the
aligned evaluator requires a separate expected-status adjudication for each
such claim before it can define verification metrics for those cases. An
alignment reviewer should not adjudicate expected status in the same blinded
step. Use an independent qualified adjudicator and the benchmark's documented
evidence policy; do not copy the model's predicted status as the expected
status.

The adjudication input is an `EvaluationAdjudications` JSON document with:
`run_id`, and an `adjudications` array. Each entry requires `case_id`,
`unmatched_claim_id` (the generated claim reference), `claim_content_sha256`,
`expected_status`, `adjudicator`, and `rationale`. The `run_id` is the exact
`evaluation_run_id` emitted by the aligned report. It can be derived from the
final alignment before creating adjudications:

```powershell
& $Python -c "import sys; from pathlib import Path; from evaluation.alignment import ClaimAlignmentArtifact; from evaluation.aligned_metrics import aligned_evaluation_run_id; artifact=ClaimAlignmentArtifact.model_validate_json(Path(sys.argv[1]).read_bytes()); print(aligned_evaluation_run_id(artifact))" $FinalPath
if ($LASTEXITCODE -ne 0) { throw "Could not derive the evaluation run ID." }
```

The digest is computed from the exact generated claim text after Unicode NFKC
normalization and collapsing all whitespace runs to one ASCII space; case and
punctuation are preserved. Compute it with
`evaluation.run_schemas.claim_content_sha256()` from that exact text. The
evaluator rejects stale/mismatched IDs or digests, duplicate entries, and
invalid labels. If an adjudication file is supplied, pass it with
`--adjudications`; a supplied empty file differs from no file and does not
complete required adjudications. If there are no unmatched/duplicate claims,
omit the option.

Do not fabricate an empty adjudication for an unresolved claim. If a valid
adjudication cannot be completed, proceed only if an explicitly incomplete
report is useful; the affected verification metrics remain undefined.

## Run and inspect the aligned evaluation

Evaluation is offline: it reads the retained raw capture, exact private
benchmark subset, finalized alignment, and optional adjudications. It does not
invoke production, search providers, or an LLM. It does compute metrics from
benchmark labels, so run it only after the blinded alignment has been
finalized and validated.

```powershell
if (Test-Path -LiteralPath $ReportPath) { throw "Evaluation report already exists; use a new output path." }
& $Python -m evaluation.aligned_evaluate `
  --raw $RawPath `
  --benchmark $SubsetPath `
  --alignment $FinalPath `
  --output $ReportPath
if ($LASTEXITCODE -ne 0) { throw "Aligned evaluation failed." }
```

When adjudications are required and complete, include:

```powershell
  --adjudications (Join-Path $CampaignRoot "adjudications.json")
```

Inspect report completeness and high-level outcomes without dumping research
content into the terminal:

```powershell
$Report = Get-Content -LiteralPath $ReportPath -Raw | ConvertFrom-Json
if ($Report.record_type -ne "nexusai_aligned_evaluation_report" -or $Report.schema_version -ne 1) {
    throw "Unexpected aligned report type or schema version."
}
$Report | Select-Object evaluation_run_id, alignment_id, alignment_revision,
    raw_capture_id, benchmark_schema_version, case_count,
    workflow_completed_case_count, workflow_completion_rate, complete,
    incomplete_reasons | Format-List
$Report.per_case | Select-Object case_id, workflow_outcome,
    eligible_for_claim_scoring, expected_claim_count, matched_claim_count,
    missing_prediction_count, unmatched_generated_claim_count,
    duplicate_claim_count, ambiguous_generated_claim_count,
    unresolved_expected_claim_count, claim_coverage | Format-Table
```

Do not report a single headline score without its denominator, completeness
status, per-case outcomes, missing/no-prediction counts, unresolved alignment
counts, unmatched/duplicate adjudication counts, and defined/undefined case
counts. `claim_coverage` is matched expected claims divided by assessed
expected claims. Verification aggregate values are macro means over cases
where that metric is defined; the report also provides confusion counts and
defined/undefined case counts. Retrieval metrics are available only for
completed workflows and use the benchmark's relevant-source labels.

Citation relevance and citation support are distinct metrics in the separate
legacy evaluation schema, but they are not produced by this raw-capture /
aligned-evaluation path. The current aligned report records citation alignment
as `not_implemented`; do not present citation quality as measured. Report
Markdown and references remain available for separate qualitative inspection,
but any future citation evaluation requires its own explicit human-reviewed
claim-to-citation association artifact.

## Retention and closeout

Keep, in the access-controlled campaign directory:

- The exact benchmark subset and frozen benchmark source version.
- The raw capture JSON and all execution metadata.
- Alignment draft, reviewer template/input, and finalized/revised artifacts.
- Any separate adjudications and the aligned report.
- A campaign record documenting approvals, configuration identifiers (never
  credential values), case selection, reviewer/adjudicator identities, and
  known deviations.

Copy the campaign directory to an approved protected archive after validating
the copies and hashes. The `artifacts` directory is ignored by Git; confirm
that these files have not been staged before any later commit. Hashes identify
inputs but cannot reconstruct them, establish source truth, or prove that a
file was never replaced. The raw workflow stores merged/reranked results, not
raw provider responses. A four-case pilot is not a complete benchmark and
does not justify broad performance claims. Expand to the full benchmark only
after reviewing costs, failures, privacy, alignment agreement, and the
limitations revealed by this pilot.
