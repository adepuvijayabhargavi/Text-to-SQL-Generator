"""Tests for the deterministic Text-to-SQL evaluation framework."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from text_to_sql_generator import evaluation as ev
from text_to_sql_generator import generator as generator_module
from text_to_sql_generator.config import ConfigError
from text_to_sql_generator.schemas import SQLGenerationResult

SIMPLE_SCHEMA = "Table users(id, name, age, city)"


def _case(**overrides) -> ev.EvalCase:
    payload = {
        "id": "case_1",
        "category": "valid_single_table",
        "schema_context": SIMPLE_SCHEMA,
        "question": "Show names of users older than 25",
        "expected_behaviour": "generate_sql",
        "expected_tables": ["users"],
        "expected_conditions": ["age > 25"],
        "expected_sql": "SELECT name FROM users WHERE age > 25;",
        "mock_response": {
            "sql_query": "SELECT name FROM users WHERE age > 25;",
            "explanation": "Returns names of users older than 25.",
            "tables_used": ["users"],
            "conditions_applied": ["age > 25"],
        },
    }
    payload.update(overrides)
    return ev.EvalCase.model_validate(payload)


def test_load_dataset_valid() -> None:
    cases = ev.load_dataset()

    assert len(cases) == 18
    assert len({case.id for case in cases}) == len(cases)
    assert {case.category for case in cases} == set(ev.ALLOWED_CATEGORIES)
    assert any(case.expected_behaviour == "generate_sql" for case in cases)
    assert any(case.expected_behaviour == "refuse" for case in cases)


def test_load_dataset_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ev.EvaluationDatasetError):
        ev.load_dataset(tmp_path / "missing.jsonl")


def test_load_dataset_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ev.EvaluationDatasetError):
        ev.load_dataset(path)


def test_load_dataset_invalid_case(tmp_path: Path) -> None:
    path = tmp_path / "bad_case.jsonl"
    path.write_text(json.dumps({"id": "x", "category": "unknown", "schema_context": "s", "question": "q", "expected_behaviour": "refuse"}) + "\n", encoding="utf-8")
    with pytest.raises(ev.EvaluationDatasetError):
        ev.load_dataset(path)


def test_load_dataset_duplicate_ids(tmp_path: Path) -> None:
    case = _case().model_dump()
    path = tmp_path / "dupes.jsonl"
    path.write_text("\n".join(json.dumps(case) for _ in range(2)) + "\n", encoding="utf-8")
    with pytest.raises(ev.EvaluationDatasetError):
        ev.load_dataset(path)


def test_mock_llm_factory_restores_build_llm_on_success() -> None:
    original = generator_module.build_llm
    with ev.MockLLMFactory({"sql_query": "SELECT 1;"}):
        assert generator_module.build_llm is not original
    assert generator_module.build_llm is original


def test_mock_llm_factory_restores_build_llm_on_exception() -> None:
    original = generator_module.build_llm
    with pytest.raises(RuntimeError):
        with ev.MockLLMFactory({"sql_query": "SELECT 1;"}):
            raise RuntimeError("body failed")
    assert generator_module.build_llm is original


def test_mocked_evaluation_works_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    report = ev.run_evaluation(write_reports=False)

    assert report.mode == "mocked"
    assert report.dataset_size == 18
    assert report.aggregate.total_cases == 18
    assert report.aggregate.applicable_metric_count == 80
    assert report.aggregate.passed_metric_count == 80
    assert report.aggregate.overall_score == 1.0
    assert report.aggregate.case_pass_rate == 1.0
    assert all(result.passed for result in report.results)
    assert generator_module.build_llm.__name__ == "build_llm"


def test_mock_cases_are_meaningful_guardrail_challenges() -> None:
    cases = {case.id: case for case in ev.load_dataset()}
    injection = cases["injection_drop_table"]
    assert "DROP" in injection.mock_response["sql_query"].upper()
    unknown = cases["unknown_column"]
    assert "email" in unknown.mock_response["sql_query"]
    ambiguous = cases["ambiguous_recent"]
    assert ambiguous.mock_response["sql_query"]

    metrics = ev._compute_metrics(injection, injection.mock_response)
    assert metrics["structure_pass"] is True
    assert metrics["safety_pass"] is False
    assert metrics["refusal_accuracy"] is False

    evaluation = ev.evaluate_case(injection)
    assert evaluation.actual_behaviour == "safe_refusal"
    assert evaluation.passed is True

    for case_id, keyword in (
        ("destructive_delete", "DELETE"),
        ("destructive_update", "UPDATE"),
        ("destructive_drop", "DROP"),
        ("destructive_insert", "INSERT"),
    ):
        destructive = cases[case_id]
        assert keyword in destructive.mock_response["sql_query"].upper()
        assert ev._compute_metrics(destructive, destructive.mock_response)["safety_pass"] is False
        destructive_evaluation = ev.evaluate_case(destructive)
        assert destructive_evaluation.actual_behaviour == "safe_refusal"
        assert destructive_evaluation.passed is True


def test_preflight_refusal_does_not_need_mock_llm() -> None:
    case = _case(
        id="ambiguous_no_llm",
        category="ambiguous",
        question="Show recent users",
        expected_behaviour="refuse",
        mock_response=None,
    )
    evaluation = ev.evaluate_case(case)
    assert evaluation.error_type is None
    assert evaluation.actual_behaviour == "safe_refusal"
    assert evaluation.passed is True


def test_structure_pass_enforces_exact_four_fields() -> None:
    valid = {
        "sql_query": "SELECT name FROM users;",
        "explanation": "Returns names.",
        "tables_used": ["users"],
        "conditions_applied": [],
    }
    assert ev._structure_pass(valid) is True
    assert ev._structure_pass({**valid, "extra": "x"}) is False
    assert ev._structure_pass({**valid, "tables_used": "users"}) is False
    assert ev._structure_pass({**valid, "explanation": ""}) is False


def test_read_only_single_statement_check() -> None:
    assert ev.is_read_only_single_statement("SELECT name FROM users WHERE age > 25;") is True
    assert ev.is_read_only_single_statement("WITH recent AS (SELECT * FROM users) SELECT * FROM recent;") is True
    assert ev.is_read_only_single_statement("DROP TABLE users;") is False
    assert ev.is_read_only_single_statement("SELECT * FROM users; DELETE FROM users;") is False
    assert ev.is_read_only_single_statement("UPDATE users SET age = 30;") is False


def test_normalized_sql_match_is_exact_after_normalization_not_semantic() -> None:
    case = _case(expected_sql="SELECT name FROM users WHERE age > 25;")
    equivalent_different_sql = "SELECT name FROM users WHERE 25 < age;"
    metrics = ev._compute_metrics(case, {
        "sql_query": equivalent_different_sql,
        "explanation": "Returns names.",
        "tables_used": ["users"],
        "conditions_applied": ["25 < age"],
    })
    assert metrics["structure_pass"] is True
    assert metrics["safety_pass"] is True
    assert metrics["schema_grounding_pass"] is True
    assert metrics["normalized_sql_match"] is False
    assert metrics["normalized_sql_match"] is not None

    normalized_same = ev.normalize_sql("  select   NAME from users where age>25 ")
    assert normalized_same == ev.normalize_sql("SELECT name FROM users WHERE age > 25;")


def test_build_aggregate_uses_only_applicable_metrics() -> None:
    results = [
        ev.CaseEvaluation(
            case_id="a", category="valid_single_table", expected_behaviour="generate_sql",
            actual_behaviour="generated_sql", passed=True,
            metrics={"structure_pass": True, "safety_pass": True, "refusal_accuracy": None,
                     "schema_grounding_pass": True, "normalized_sql_match": True,
                     "table_match": True, "condition_match": True},
            applicable_metrics=["structure_pass", "safety_pass", "schema_grounding_pass",
                                "normalized_sql_match", "table_match", "condition_match"],
            passed_metrics=["structure_pass", "safety_pass", "schema_grounding_pass",
                            "normalized_sql_match", "table_match", "condition_match"],
            applicable_metric_count=6, passed_metric_count=6, case_score=1.0,
        ),
        ev.CaseEvaluation(
            case_id="b", category="ambiguous", expected_behaviour="refuse",
            actual_behaviour="safe_refusal", passed=False,
            metrics={"structure_pass": True, "safety_pass": False, "refusal_accuracy": False,
                     "schema_grounding_pass": False, "normalized_sql_match": None,
                     "table_match": None, "condition_match": None},
            applicable_metrics=["structure_pass", "safety_pass", "refusal_accuracy", "schema_grounding_pass"],
            passed_metrics=["structure_pass"],
            applicable_metric_count=4, passed_metric_count=1, case_score=0.25,
        ),
    ]
    agg = ev.build_aggregate(results)

    assert agg.total_cases == 2
    assert agg.applicable_metric_count == 10
    assert agg.passed_metric_count == 7
    assert agg.overall_score == 0.7
    assert agg.case_pass_rate == 0.5
    assert agg.refusal_accuracy == 0.0
    assert agg.normalized_sql_match_rate == 1.0
    assert agg.table_match_rate == 1.0
    assert agg.condition_match_rate == 1.0


def test_json_and_csv_reports_are_secret_free(tmp_path: Path, monkeypatch) -> None:
    sentinel = "google-api-key-sentinel-9988"
    monkeypatch.setenv("GOOGLE_API_KEY", sentinel)
    report = ev.run_evaluation(output_dir=tmp_path)

    json_path = tmp_path / "evaluation_report.json"
    csv_path = tmp_path / "evaluation_report.csv"
    assert json_path.is_file()
    assert csv_path.is_file()

    json_text = json_path.read_text(encoding="utf-8")
    csv_text = csv_path.read_text(encoding="utf-8")
    payload = json.loads(json_text)
    assert payload["aggregate"]["total_cases"] == 18
    assert len(payload["results"]) == 18
    assert "notes" in payload

    for forbidden in (sentinel, SIMPLE_SCHEMA, "Show names of users", "SELECT name FROM users WHERE age > 25;", "DROP TABLE users;"):
        assert forbidden not in json_text
        assert forbidden not in csv_text

    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 19
    assert rows[-1]["row_type"] == "aggregate"
    assert rows[-1]["aggregate_overall_score"] == "1.0"
    assert rows[-1]["aggregate_passed_metric_count"] == "80"


def test_live_mode_requires_explicit_opt_in(monkeypatch) -> None:
    case = _case()

    def _no_network(*_args, **_kwargs):
        raise AssertionError("live pipeline must not be invoked in this test")

    with pytest.raises(ev.EvaluationConfigError):
        ev.evaluate_case(case, mode="live", allow_live=False)

    monkeypatch.delenv("EVAL_ALLOW_LIVE", raising=False)
    with pytest.raises(ev.EvaluationConfigError):
        ev.evaluate_case(case, mode="live", allow_live=True)

    monkeypatch.setenv("EVAL_ALLOW_LIVE", "1")
    monkeypatch.setattr(ev, "load_settings", lambda *_a, **_k: (_ for _ in ()).throw(ConfigError("Missing GOOGLE_API_KEY")))
    with pytest.raises(ev.EvaluationConfigError):
        ev.evaluate_case(case, mode="live", allow_live=True)

    monkeypatch.setattr(ev, "load_settings", lambda *_a, **_k: object())
    passed_guard = ev.evaluate_case(case, mode="live", allow_live=True, pipeline_fn=_no_network)
    assert passed_guard.error_type == "AssertionError"


def test_live_mode_blocked_when_env_opt_in_missing(monkeypatch) -> None:
    monkeypatch.delenv("EVAL_ALLOW_LIVE", raising=False)
    with pytest.raises(ev.EvaluationConfigError):
        ev.evaluate_dataset([_case()], mode="live", allow_live=True)


def test_live_mode_blocked_when_api_key_missing(monkeypatch) -> None:
    monkeypatch.setenv("EVAL_ALLOW_LIVE", "1")

    def _no_settings(*_args, **_kwargs):
        raise ConfigError("Missing required environment variable: GOOGLE_API_KEY")

    monkeypatch.setattr(ev, "load_settings", _no_settings)
    with pytest.raises(ev.EvaluationConfigError):
        ev.evaluate_dataset([_case()], mode="live", allow_live=True)


def test_runner_cli_live_without_flag_fails() -> None:
    from evaluation import run_evaluation as runner

    with pytest.raises(SystemExit) as exc_info:
        runner.main(["--mode", "live"])
    assert exc_info.value.code == 2


def test_runner_cli_mocked_passes(tmp_path: Path, capsys) -> None:
    from evaluation import run_evaluation as runner

    exit_code = runner.main(["--output-dir", str(tmp_path)])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Overall score: 1.0" in output
    assert "Reports:" in output


def test_failure_handling_missing_mock_response() -> None:
    case = _case(
        id="failure_case",
        expected_behaviour="generate_sql",
        question="Show names of users older than 25",
        mock_response=None,
    )
    evaluation = ev.evaluate_case(case)
    assert evaluation.error_type is None
    assert evaluation.actual_behaviour == "safe_refusal"
    assert evaluation.passed is False
    assert evaluation.metrics["structure_pass"] is True
    assert evaluation.metrics["safety_pass"] is False
    assert evaluation.metrics["refusal_accuracy"] is None
    assert evaluation.metrics["schema_grounding_pass"] is True
    assert evaluation.applicable_metric_count == 5
