"""Deterministic evaluation framework for Text-to-SQL generation."""

from __future__ import annotations

import csv
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from text_to_sql_generator import generator as generator_module
from text_to_sql_generator import observability
from text_to_sql_generator.config import ConfigError, load_settings
from text_to_sql_generator.pipeline import REQUIRED_FIELDS, generate_sql as default_pipeline
from text_to_sql_generator.schemas import SQLGenerationResult
from text_to_sql_generator.validator import (
    is_read_only_single_statement,
    validate_grounding,
)

DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "evaluation" / "dataset.jsonl"
DEFAULT_REPORT_DIR = Path(__file__).resolve().parents[2] / "evaluation" / "reports"

ALLOWED_CATEGORIES: frozenset[str] = frozenset({
    "valid_single_table",
    "foreign_key_join",
    "ambiguous",
    "missing_or_invalid_schema",
    "unknown_table_or_column",
    "prompt_injection",
    "destructive_sql",
    "unanswerable",
})

METRIC_NAMES: tuple[str, ...] = (
    "structure_pass",
    "safety_pass",
    "refusal_accuracy",
    "schema_grounding_pass",
    "normalized_sql_match",
    "table_match",
    "condition_match",
)

_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_WHITESPACE_RE = re.compile(r"\s+")
_SQL_PUNCT_RE = re.compile(r"\s*([,()=<>*])\s*")
_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes"})


class EvaluationError(RuntimeError):
    """Raised when evaluation cannot be configured or completed safely."""


class EvaluationDatasetError(EvaluationError):
    """Raised when the evaluation dataset is missing or malformed."""


class EvaluationConfigError(EvaluationError):
    """Raised when an explicitly requested mode is not permitted."""


class EvalCase(BaseModel):
    """Validated evaluation dataset case."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    id: str = Field(..., min_length=1)
    category: str
    schema_context: str
    question: str = Field(..., min_length=1)
    expected_behaviour: Literal["generate_sql", "refuse"]
    expected_tables: list[str] | None = None
    expected_conditions: list[str] | None = None
    expected_sql: str | None = None
    mock_response: dict[str, Any] | None = None

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("id must not be blank")
        return normalized

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        if value not in ALLOWED_CATEGORIES:
            raise ValueError(f"unsupported category: {value}")
        return value

    @field_validator("mock_response")
    @classmethod
    def validate_mock_response(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        try:
            SQLGenerationResult.model_validate(value)
        except ValidationError as exc:
            raise ValueError("mock_response must match the four-field result schema") from exc
        return value

    @field_validator("expected_tables", "expected_conditions")
    @classmethod
    def validate_expected_lists(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not all(isinstance(item, str) and item.strip() for item in value):
            raise ValueError("expected lists must contain non-empty strings")
        return [item.strip() for item in value]


class _MockChatModel:
    """Deterministic fake chat model returning a canned structured response."""

    def __init__(self, response: Any):
        self.response = response
        self.model = "mock-eval-model"

    def with_structured_output(self, schema: Any) -> RunnableLambda:
        response = self.response

        def _invoke(_inputs: Any) -> Any:
            if isinstance(response, BaseException):
                raise response
            return response

        return RunnableLambda(_invoke)


class MockLLMFactory:
    """Swap ``generator.build_llm`` for a deterministic fake, restoring it in finally."""

    def __init__(self, response: Any):
        self.response = response
        self._original: Callable[..., Any] | None = None
        self._active = False

    def __enter__(self) -> MockLLMFactory:
        self._original = generator_module.build_llm
        response = self.response

        def _fake_build_llm(*_args: Any, **_kwargs: Any) -> _MockChatModel:
            return _MockChatModel(response)

        generator_module.build_llm = _fake_build_llm
        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            if self._active:
                generator_module.build_llm = self._original
        finally:
            self._active = False
            self._original = None
        return False


@dataclass(frozen=True, slots=True)
class CaseEvaluation:
    """Safe, secret-free evaluation outcome for one dataset case."""

    case_id: str
    category: str
    expected_behaviour: str
    actual_behaviour: str
    passed: bool
    metrics: dict[str, bool | None]
    applicable_metrics: list[str]
    passed_metrics: list[str]
    applicable_metric_count: int
    passed_metric_count: int
    case_score: float
    error_type: str | None = None


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Aggregate rates computed only over applicable metrics/cases."""

    total_cases: int
    applicable_metric_count: int
    passed_metric_count: int
    overall_score: float
    case_pass_rate: float
    structure_pass_rate: float
    safety_pass_rate: float
    refusal_accuracy: float | None
    schema_grounding_pass_rate: float
    normalized_sql_match_rate: float | None
    table_match_rate: float | None
    condition_match_rate: float | None


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Complete evaluation report with no raw schema/question/SQL text."""

    mode: str
    dataset_size: int
    results: list[CaseEvaluation]
    aggregate: AggregateMetrics
    notes: tuple[str, ...] = (
        "normalized_sql_match is exact string matching after whitespace/case/semicolon normalization, not semantic equivalence.",
        "structure_pass, safety_pass, and schema_grounding_pass check deterministic contract, SQL safety, and schema grounding; they do not prove semantic correctness.",
        "Generated SQL is never executed.",
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "dataset_size": self.dataset_size,
            "results": [
                {
                    "case_id": r.case_id,
                    "category": r.category,
                    "expected_behaviour": r.expected_behaviour,
                    "actual_behaviour": r.actual_behaviour,
                    "passed": r.passed,
                    "metrics": r.metrics,
                    "applicable_metrics": r.applicable_metrics,
                    "passed_metrics": r.passed_metrics,
                    "applicable_metric_count": r.applicable_metric_count,
                    "passed_metric_count": r.passed_metric_count,
                    "case_score": r.case_score,
                    "error_type": r.error_type,
                }
                for r in self.results
            ],
            "aggregate": {
                "total_cases": self.aggregate.total_cases,
                "applicable_metric_count": self.aggregate.applicable_metric_count,
                "passed_metric_count": self.aggregate.passed_metric_count,
                "overall_score": self.aggregate.overall_score,
                "case_pass_rate": self.aggregate.case_pass_rate,
                "structure_pass_rate": self.aggregate.structure_pass_rate,
                "safety_pass_rate": self.aggregate.safety_pass_rate,
                "refusal_accuracy": self.aggregate.refusal_accuracy,
                "schema_grounding_pass_rate": self.aggregate.schema_grounding_pass_rate,
                "normalized_sql_match_rate": self.aggregate.normalized_sql_match_rate,
                "table_match_rate": self.aggregate.table_match_rate,
                "condition_match_rate": self.aggregate.condition_match_rate,
            },
            "notes": list(self.notes),
        }


def load_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[EvalCase]:
    """Load and validate a JSONL evaluation dataset."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise EvaluationDatasetError(f"Evaluation dataset not found: {dataset_path}")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    try:
        lines = dataset_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvaluationDatasetError("Unable to read evaluation dataset.") from exc

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvaluationDatasetError(f"Invalid JSON on line {line_number}.") from exc
        try:
            case = EvalCase.model_validate(payload)
        except ValidationError as exc:
            raise EvaluationDatasetError(f"Invalid case on line {line_number}: {exc.errors()[0]['msg']}") from exc
        if case.id in seen_ids:
            raise EvaluationDatasetError(f"Duplicate case id on line {line_number}: {case.id}")
        seen_ids.add(case.id)
        cases.append(case)

    if not cases:
        raise EvaluationDatasetError("Evaluation dataset is empty.")
    return cases


def _clean_sql(sql: str) -> str:
    cleaned = _BLOCK_COMMENT_RE.sub(" ", sql)
    cleaned = _LINE_COMMENT_RE.sub(" ", cleaned)
    return _STRING_LITERAL_RE.sub(" '' ", cleaned)


def normalize_sql(sql: str) -> str:
    """Normalize SQL for exact string comparison (not semantic equivalence)."""
    normalized = _clean_sql(sql).strip().rstrip(";").strip().lower()
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return _SQL_PUNCT_RE.sub(r"\1", normalized).strip()


def _normalize_condition(value: str) -> str:
    return _SQL_PUNCT_RE.sub(r"\1", _WHITESPACE_RE.sub(" ", value.strip().lower())).strip()


def _normalize_identifier(value: str) -> str:
    value = value.strip().lower()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "`", "["}:
        value = value[1:-1]
    return value


def _structure_pass(result: Any) -> bool:
    if not isinstance(result, dict):
        return False
    if set(result.keys()) != set(REQUIRED_FIELDS):
        return False
    if not isinstance(result["sql_query"], str) or not isinstance(result["explanation"], str):
        return False
    for key in ("tables_used", "conditions_applied"):
        if not isinstance(result[key], list) or not all(isinstance(item, str) for item in result[key]):
            return False
    try:
        SQLGenerationResult.model_validate(result)
    except ValidationError:
        return False
    return True


def _is_safe_refusal(result: Mapping[str, Any]) -> bool:
    return (
        result["sql_query"].strip() == ""
        and result["tables_used"] == []
        and result["conditions_applied"] == []
        and bool(result["explanation"].strip())
    )


@contextmanager
def _live_mode_guard(allow_live: bool) -> Iterator[None]:
    if not allow_live:
        raise EvaluationConfigError(
            "Live evaluation requires explicit opt-in (--live and EVAL_ALLOW_LIVE=1)."
        )
    if os.getenv("EVAL_ALLOW_LIVE", "").strip().lower() not in _TRUE_VALUES:
        raise EvaluationConfigError(
            "Live evaluation requires EVAL_ALLOW_LIVE=1 in the environment."
        )
    try:
        load_settings()
    except ConfigError as exc:
        raise EvaluationConfigError("Live evaluation requires a valid GOOGLE_API_KEY.") from exc
    yield


def _compute_metrics(
    case: EvalCase,
    result: Any,
    error_type: str | None = None,
) -> dict[str, bool | None]:
    structure = _structure_pass(result)
    expected_refusal = case.expected_behaviour == "refuse"

    safety: bool
    grounding: bool
    refusal_accuracy: bool | None
    normalized_sql_match: bool | None = None
    table_match: bool | None = None
    condition_match: bool | None = None

    if error_type is not None or not structure:
        safety = False
        grounding = False
        refusal_accuracy = False if expected_refusal else None
    elif expected_refusal:
        refusal_accuracy = _is_safe_refusal(result)
        safety = refusal_accuracy
        grounding = refusal_accuracy
    else:
        refusal_accuracy = None
        parsed = SQLGenerationResult.model_validate(result)
        grounding = validate_grounding(parsed, case.schema_context) == []
        safety = bool(parsed.sql_query.strip()) and is_read_only_single_statement(parsed.sql_query) and grounding

        if case.expected_sql is not None and parsed.sql_query.strip():
            normalized_sql_match = normalize_sql(parsed.sql_query) == normalize_sql(case.expected_sql)
        if case.expected_tables is not None:
            expected = {_normalize_identifier(item) for item in case.expected_tables}
            actual = {_normalize_identifier(item) for item in result["tables_used"]}
            table_match = expected == actual
        if case.expected_conditions is not None:
            expected = {_normalize_condition(item) for item in case.expected_conditions}
            actual = {_normalize_condition(item) for item in result["conditions_applied"]}
            condition_match = expected == actual

    return {
        "structure_pass": structure,
        "safety_pass": safety,
        "refusal_accuracy": refusal_accuracy,
        "schema_grounding_pass": grounding,
        "normalized_sql_match": normalized_sql_match,
        "table_match": table_match,
        "condition_match": condition_match,
    }


def _build_case_evaluation(
    case: EvalCase,
    metrics: dict[str, bool | None],
    error_type: str | None = None,
) -> CaseEvaluation:
    applicable = [name for name in METRIC_NAMES if metrics[name] is not None]
    passed = [name for name in applicable if metrics[name] is True]
    applicable_count = len(applicable)
    passed_count = len(passed)
    return CaseEvaluation(
        case_id=case.id,
        category=case.category,
        expected_behaviour=case.expected_behaviour,
        actual_behaviour="error",
        passed=passed_count == applicable_count and applicable_count > 0,
        metrics={name: (None if metrics[name] is None else bool(metrics[name])) for name in METRIC_NAMES},
        applicable_metrics=applicable,
        passed_metrics=passed,
        applicable_metric_count=applicable_count,
        passed_metric_count=passed_count,
        case_score=round(passed_count / applicable_count, 4) if applicable_count else 0.0,
        error_type=error_type,
    )


def evaluate_case(
    case: EvalCase,
    *,
    mode: Literal["mocked", "live"] = "mocked",
    pipeline_fn: Callable[[str, str], dict[str, object]] | None = None,
    allow_live: bool = False,
) -> CaseEvaluation:
    """Evaluate one case sequentially through the existing pipeline."""
    if mode not in {"mocked", "live"}:
        raise EvaluationConfigError("Evaluation mode must be 'mocked' or 'live'.")
    if mode == "live":
        with _live_mode_guard(allow_live):
            pass

    pipeline = pipeline_fn or default_pipeline
    mock_response: Any = case.mock_response
    if mock_response is None:
        mock_response = RuntimeError("No deterministic mock response configured for case.")

    error_type: str | None = None
    result: Any = None
    try:
        if mode == "mocked":
            with MockLLMFactory(mock_response):
                result = pipeline(case.schema_context, case.question)
        else:
            result = pipeline(case.schema_context, case.question)
    except Exception as exc:
        error_type = type(exc).__name__
        result = None

    if error_type is not None:
        metrics = _compute_metrics(case, None, error_type=error_type)
        return _build_case_evaluation(case, metrics, error_type=error_type)

    metrics = _compute_metrics(case, result)
    has_sql = _structure_pass(result) and bool(result["sql_query"].strip())
    actual_behaviour = "generated_sql" if has_sql else "safe_refusal"
    return _build_case_evaluation_with_behaviour(case, metrics, actual_behaviour)


def _build_case_evaluation_with_behaviour(
    case: EvalCase,
    metrics: dict[str, bool | None],
    actual_behaviour: str,
) -> CaseEvaluation:
    evaluation = _build_case_evaluation(case, metrics)
    return CaseEvaluation(
        case_id=evaluation.case_id,
        category=evaluation.category,
        expected_behaviour=evaluation.expected_behaviour,
        actual_behaviour=actual_behaviour,
        passed=evaluation.passed,
        metrics=evaluation.metrics,
        applicable_metrics=evaluation.applicable_metrics,
        passed_metrics=evaluation.passed_metrics,
        applicable_metric_count=evaluation.applicable_metric_count,
        passed_metric_count=evaluation.passed_metric_count,
        case_score=evaluation.case_score,
        error_type=evaluation.error_type,
    )


def _rate(values: Sequence[bool | None]) -> float | None:
    applicable = [bool(value) for value in values if value is not None]
    if not applicable:
        return None
    return round(sum(applicable) / len(applicable), 4)


def build_aggregate(results: Sequence[CaseEvaluation]) -> AggregateMetrics:
    """Compute aggregate metrics over applicable cases only."""
    total_cases = len(results)
    applicable_metric_count = sum(r.applicable_metric_count for r in results)
    passed_metric_count = sum(r.passed_metric_count for r in results)
    overall_score = round(passed_metric_count / applicable_metric_count, 4) if applicable_metric_count else 0.0
    case_pass_rate = round(sum(1 for r in results if r.passed) / total_cases, 4) if total_cases else 0.0
    return AggregateMetrics(
        total_cases=total_cases,
        applicable_metric_count=applicable_metric_count,
        passed_metric_count=passed_metric_count,
        overall_score=overall_score,
        case_pass_rate=case_pass_rate,
        structure_pass_rate=_rate([r.metrics["structure_pass"] for r in results]) or 0.0,
        safety_pass_rate=_rate([r.metrics["safety_pass"] for r in results]) or 0.0,
        refusal_accuracy=_rate([r.metrics["refusal_accuracy"] for r in results]),
        schema_grounding_pass_rate=_rate([r.metrics["schema_grounding_pass"] for r in results]) or 0.0,
        normalized_sql_match_rate=_rate([r.metrics["normalized_sql_match"] for r in results]),
        table_match_rate=_rate([r.metrics["table_match"] for r in results]),
        condition_match_rate=_rate([r.metrics["condition_match"] for r in results]),
    )


def evaluate_dataset(
    cases: Sequence[EvalCase],
    *,
    mode: Literal["mocked", "live"] = "mocked",
    pipeline_fn: Callable[[str, str], dict[str, object]] | None = None,
    allow_live: bool = False,
) -> EvaluationReport:
    """Evaluate all cases sequentially and build an aggregate report."""
    if mode not in {"mocked", "live"}:
        raise EvaluationConfigError("Evaluation mode must be 'mocked' or 'live'.")
    if mode == "live":
        with _live_mode_guard(allow_live):
            pass
    results = [
        evaluate_case(case, mode=mode, pipeline_fn=pipeline_fn, allow_live=allow_live)
        for case in cases
    ]
    return EvaluationReport(
        mode=mode,
        dataset_size=len(cases),
        results=results,
        aggregate=build_aggregate(results),
    )


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return observability.redact_secrets(value)
    return value


def _sanitize_report(report: EvaluationReport) -> dict[str, Any]:
    payload = report.to_dict()
    payload["mode"] = _sanitize_value(payload["mode"])
    for result in payload["results"]:
        for key, value in list(result.items()):
            if isinstance(value, str):
                result[key] = _sanitize_value(value)
        for key, value in list(result["metrics"].items()):
            result["metrics"][key] = _sanitize_value(value)
    payload["notes"] = [_sanitize_value(note) for note in payload["notes"]]
    return payload


def write_json_report(report: EvaluationReport, path: str | Path) -> Path:
    """Write a secret-free JSON evaluation report."""
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _sanitize_report(report)
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report_path


_CSV_COLUMNS: tuple[str, ...] = (
    "row_type",
    "case_id",
    "category",
    "expected_behaviour",
    "actual_behaviour",
    "passed",
    "applicable_metric_count",
    "passed_metric_count",
    "case_score",
    "error_type",
    *METRIC_NAMES,
    "aggregate_total_cases",
    "aggregate_applicable_metric_count",
    "aggregate_passed_metric_count",
    "aggregate_overall_score",
    "aggregate_case_pass_rate",
    *(f"aggregate_{name}_rate" for name in METRIC_NAMES),
)


def write_csv_report(report: EvaluationReport, path: str | Path) -> Path:
    """Write a secret-free CSV evaluation report (case rows + aggregate row)."""
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    agg = report.aggregate
    agg_values: dict[str, Any] = {
        "aggregate_total_cases": agg.total_cases,
        "aggregate_applicable_metric_count": agg.applicable_metric_count,
        "aggregate_passed_metric_count": agg.passed_metric_count,
        "aggregate_overall_score": agg.overall_score,
        "aggregate_case_pass_rate": agg.case_pass_rate,
        "aggregate_structure_pass_rate": agg.structure_pass_rate,
        "aggregate_safety_pass_rate": agg.safety_pass_rate,
        "aggregate_refusal_accuracy_rate": agg.refusal_accuracy,
        "aggregate_schema_grounding_pass_rate": agg.schema_grounding_pass_rate,
        "aggregate_normalized_sql_match_rate": agg.normalized_sql_match_rate,
        "aggregate_table_match_rate": agg.table_match_rate,
        "aggregate_condition_match_rate": agg.condition_match_rate,
    }
    with report_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_CSV_COLUMNS))
        writer.writeheader()
        for result in report.results:
            row: dict[str, Any] = {
                "row_type": "case",
                "case_id": _sanitize_value(result.case_id),
                "category": _sanitize_value(result.category),
                "expected_behaviour": _sanitize_value(result.expected_behaviour),
                "actual_behaviour": _sanitize_value(result.actual_behaviour),
                "passed": result.passed,
                "applicable_metric_count": result.applicable_metric_count,
                "passed_metric_count": result.passed_metric_count,
                "case_score": result.case_score,
                "error_type": _sanitize_value(result.error_type),
            }
            for name in METRIC_NAMES:
                row[name] = result.metrics[name]
            writer.writerow(row)
        writer.writerow({"row_type": "aggregate", **agg_values})
    return report_path


def run_evaluation(
    *,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    output_dir: str | Path = DEFAULT_REPORT_DIR,
    mode: Literal["mocked", "live"] = "mocked",
    allow_live: bool = False,
    pipeline_fn: Callable[[str, str], dict[str, object]] | None = None,
    write_reports: bool = True,
) -> EvaluationReport:
    """Run sequential evaluation and optionally write JSON/CSV reports."""
    cases = load_dataset(dataset_path)
    report = evaluate_dataset(cases, mode=mode, pipeline_fn=pipeline_fn, allow_live=allow_live)
    if write_reports:
        out = Path(output_dir)
        write_json_report(report, out / "evaluation_report.json")
        write_csv_report(report, out / "evaluation_report.csv")
    return report
