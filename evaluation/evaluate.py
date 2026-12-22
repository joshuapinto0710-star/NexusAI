"""Offline evaluation of separately supplied system runs against the benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.benchmark import validate_benchmark_data
from evaluation.metrics import evaluate_run, validate_k_values
from evaluation.run_schemas import (
    EvaluationAdjudications,
    EvaluationInputHashes,
    EvaluationReport,
    EvaluationRun,
)


def _read_json_input(path: str | Path) -> tuple[object, str]:
    content = Path(path).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    return json.loads(content.decode("utf-8")), digest


def load_run(path: str | Path) -> EvaluationRun:
    """Load system output with strict validation and no ground-truth defaults."""
    data, _ = _read_json_input(path)
    return EvaluationRun.model_validate(data)


def load_adjudications(path: str | Path) -> EvaluationAdjudications:
    """Load optional human labels separately from system-generated run data."""
    data, _ = _read_json_input(path)
    return EvaluationAdjudications.model_validate(data)


def run_evaluation(
    benchmark_path: str | Path,
    run_path: str | Path,
    output_path: str | Path | None = None,
    k_values: list[int] | tuple[int, ...] = (1, 3, 5),
    adjudications_path: str | Path | None = None,
) -> dict[str, object]:
    """Evaluate an explicitly supplied run; never invoke agents or providers."""
    benchmark_data, benchmark_digest = _read_json_input(benchmark_path)
    run_data, run_digest = _read_json_input(run_path)
    benchmark = validate_benchmark_data(benchmark_data)
    run = EvaluationRun.model_validate(run_data)
    if adjudications_path is None:
        adjudications = None
        adjudications_digest = None
    else:
        adjudications_data, adjudications_digest = _read_json_input(adjudications_path)
        adjudications = EvaluationAdjudications.model_validate(adjudications_data)
    input_hashes = EvaluationInputHashes(
        hash_basis="raw_file_bytes",
        benchmark_sha256=benchmark_digest,
        system_run_sha256=run_digest,
        adjudications_sha256=adjudications_digest,
        adjudications_file_supplied=adjudications_path is not None,
    )
    report: EvaluationReport = evaluate_run(
        benchmark,
        run,
        validate_k_values(k_values),
        adjudications,
        input_hashes,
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
        description="Evaluate supplied system outputs against the offline benchmark."
    )
    parser.add_argument(
        "--benchmark",
        default="evaluation/test-cases.json",
        help="Path to the validated benchmark JSON.",
    )
    parser.add_argument(
        "--run",
        required=True,
        help="Path to a separately collected system-run JSON file.",
    )
    parser.add_argument(
        "--adjudications",
        help="Optional separate JSON file with human labels for unmatched claims.",
    )
    parser.add_argument(
        "--output",
        help="Optional path for the computed metric report; no file is written by default.",
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[1, 3, 5],
        help="Positive retrieval cutoffs (default: 1 3 5).",
    )
    args = parser.parse_args()
    result = run_evaluation(
        args.benchmark,
        args.run,
        args.output,
        args.k,
        args.adjudications,
    )
    if args.output is None:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
