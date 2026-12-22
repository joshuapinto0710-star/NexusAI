"""Offline evaluator for finalized claim-alignment artifacts."""

import argparse
import json
from pathlib import Path

from evaluation.aligned_metrics import evaluate_aligned_capture
from evaluation.alignment import (
    ClaimAlignmentArtifact,
    load_benchmark_data,
    validate_alignment_sources,
)
from evaluation.raw_capture import RawWorkflowRun
from evaluation.run_schemas import EvaluationAdjudications


def run_aligned_evaluation(
    raw_path: str | Path,
    benchmark_path: str | Path,
    alignment_path: str | Path,
    output_path: str | Path | None = None,
    adjudications_path: str | Path | None = None,
) -> dict[str, object]:
    raw_bytes = Path(raw_path).read_bytes()
    benchmark_bytes = Path(benchmark_path).read_bytes()
    alignment_bytes = Path(alignment_path).read_bytes()
    raw_run = RawWorkflowRun.model_validate_json(raw_bytes)
    benchmark = load_benchmark_data(benchmark_bytes)
    alignment = ClaimAlignmentArtifact.model_validate_json(alignment_bytes)
    validate_alignment_sources(alignment, raw_bytes, benchmark_bytes)

    if adjudications_path is None:
        adjudications = None
        adjudications_bytes = None
    else:
        adjudications_bytes = Path(adjudications_path).read_bytes()
        adjudications = EvaluationAdjudications.model_validate_json(adjudications_bytes)

    report = evaluate_aligned_capture(
        raw_run,
        benchmark,
        alignment,
        raw_bytes=raw_bytes,
        benchmark_bytes=benchmark_bytes,
        alignment_bytes=alignment_bytes,
        adjudications=adjudications,
        adjudications_bytes=adjudications_bytes,
    )
    serialized = report.model_dump(mode="json")
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(serialized, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return serialized


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a finalized alignment against a raw capture."
    )
    parser.add_argument("--raw", required=True)
    parser.add_argument("--benchmark", default="evaluation/test-cases.json")
    parser.add_argument("--alignment", required=True)
    parser.add_argument("--adjudications")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_aligned_evaluation(
        args.raw,
        args.benchmark,
        args.alignment,
        args.output,
        args.adjudications,
    )
    if args.output is None:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
