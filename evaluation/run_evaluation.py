"""CLI runner for deterministic and opt-in live Text-to-SQL evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from text_to_sql_generator import observability  # noqa: E402
from text_to_sql_generator.evaluation import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    DEFAULT_REPORT_DIR,
    EvaluationError,
    run_evaluation,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the evaluation CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="run-evaluation",
        description="Run deterministic mocked or opt-in live Gemini evaluation (SQL is never executed).",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--mode", choices=("mocked", "live"), default="mocked")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Explicit opt-in for live Gemini evaluation (also requires EVAL_ALLOW_LIVE=1 and GOOGLE_API_KEY).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run evaluation and write JSON/CSV reports."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "live" and not args.live:
        parser.error("--mode live requires --live explicit opt-in")

    mode = "live" if args.live else args.mode
    try:
        report = run_evaluation(
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            mode=mode,
            allow_live=args.live,
        )
    except EvaluationError as exc:
        print(f"Evaluation failed: {observability.redact_secrets(str(exc))}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Evaluation failed: {observability.redact_secrets(str(exc))}", file=sys.stderr)
        return 2

    agg = report.aggregate
    print(f"Mode: {report.mode}")
    print(f"Cases: {agg.total_cases}")
    print(f"Applicable metrics: {agg.applicable_metric_count}")
    print(f"Passed metrics: {agg.passed_metric_count}")
    print(f"Overall score: {agg.overall_score}")
    print(f"Case pass rate: {agg.case_pass_rate}")
    print(f"Structure pass rate: {agg.structure_pass_rate}")
    print(f"Safety pass rate: {agg.safety_pass_rate}")
    print(f"Refusal accuracy: {agg.refusal_accuracy}")
    print(f"Schema-grounding pass rate: {agg.schema_grounding_pass_rate}")
    print(f"Normalized SQL match rate: {agg.normalized_sql_match_rate}")
    print(f"Table match rate: {agg.table_match_rate}")
    print(f"Condition match rate: {agg.condition_match_rate}")
    print(f"Reports: {args.output_dir / 'evaluation_report.json'}, {args.output_dir / 'evaluation_report.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
