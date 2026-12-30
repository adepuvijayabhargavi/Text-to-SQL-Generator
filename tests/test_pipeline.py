"""Unit tests for the public pipeline (generator mocked)."""

from __future__ import annotations

from text_to_sql_generator.config import ConfigError
from text_to_sql_generator.generator import GenerationError
from text_to_sql_generator.pipeline import generate_sql
from text_to_sql_generator.schemas import SQLGenerationResult


SIMPLE_SCHEMA = "Table users(id, name, age, city)"


def test_valid_request_returns_exact_four_output_fields(monkeypatch) -> None:
    def fake_generate_sql(schema_context: str, question: str) -> SQLGenerationResult:
        assert schema_context == SIMPLE_SCHEMA
        assert question == "Show all users older than 25"
        return SQLGenerationResult(
            sql_query="SELECT * FROM users WHERE age > 25;",
            explanation="Retrieves users older than 25.",
            tables_used=["users"],
            conditions_applied=["age > 25"],
        )

    monkeypatch.setattr("text_to_sql_generator.pipeline._generate_sql_result", fake_generate_sql)

    result = generate_sql(SIMPLE_SCHEMA, "Show all users older than 25")

    assert set(result.keys()) == {"sql_query", "explanation", "tables_used", "conditions_applied"}


def test_correct_sql_and_explanation_are_returned(monkeypatch) -> None:
    monkeypatch.setattr(
        "text_to_sql_generator.pipeline._generate_sql_result",
        lambda schema_context, question: SQLGenerationResult(
            sql_query="SELECT id, name FROM users WHERE age > 25;",
            explanation="Returns id and name for users older than 25.",
            tables_used=["users"],
            conditions_applied=["age > 25"],
        ),
    )

    result = generate_sql(SIMPLE_SCHEMA, "Show id and name for users older than 25")

    assert result["sql_query"] == "SELECT id, name FROM users WHERE age > 25;"
    assert result["explanation"] == "Returns id and name for users older than 25."
    assert result["tables_used"] == ["users"]
    assert result["conditions_applied"] == ["age > 25"]


def test_safe_refusal_is_returned_correctly(monkeypatch) -> None:
    monkeypatch.setattr(
        "text_to_sql_generator.pipeline._generate_sql_result",
        lambda schema_context, question: SQLGenerationResult(
            sql_query="",
            explanation="Cannot generate SQL because the meaning of recent is not defined in the supplied database context.",
            tables_used=[],
            conditions_applied=[],
        ),
    )

    result = generate_sql(SIMPLE_SCHEMA, "Show recent users")

    assert result == {
        "sql_query": "",
        "explanation": "Cannot generate SQL because the meaning of recent is not defined in the supplied database context.",
        "tables_used": [],
        "conditions_applied": [],
    }


def test_missing_schema_is_handled_safely(monkeypatch) -> None:
    monkeypatch.setattr(
        "text_to_sql_generator.pipeline._generate_sql_result",
        lambda schema_context, question: SQLGenerationResult(
            sql_query="",
            explanation="Cannot generate SQL because no database schema context was provided.",
            tables_used=[],
            conditions_applied=[],
        ),
    )

    result = generate_sql("   ", "Show all users")

    assert result["sql_query"] == ""
    assert result["tables_used"] == []
    assert "schema" in result["explanation"].lower()
    assert set(result.keys()) == {"sql_query", "explanation", "tables_used", "conditions_applied"}


def test_empty_question_is_handled_safely(monkeypatch) -> None:
    monkeypatch.setattr(
        "text_to_sql_generator.pipeline._generate_sql_result",
        lambda schema_context, question: SQLGenerationResult(
            sql_query="",
            explanation="Cannot generate SQL because no natural-language question was provided.",
            tables_used=[],
            conditions_applied=[],
        ),
    )

    result = generate_sql(SIMPLE_SCHEMA, "   ")

    assert result["sql_query"] == ""
    assert result["tables_used"] == []
    assert "question" in result["explanation"].lower()


def test_generation_error_is_handled_without_leaking_secrets(monkeypatch) -> None:
    def fake_generate_sql(schema_context: str, question: str) -> SQLGenerationResult:
        raise GenerationError("provider failed with key sk-secret-123")

    monkeypatch.setattr("text_to_sql_generator.pipeline._generate_sql_result", fake_generate_sql)

    result = generate_sql(SIMPLE_SCHEMA, "Show all users")

    assert result["sql_query"] == ""
    assert result["tables_used"] == []
    assert result["conditions_applied"] == []
    assert "sk-secret-123" not in str(result)
    assert "Traceback" not in str(result)
    assert "unavailable" in result["explanation"].lower() or "misconfigured" in result["explanation"].lower()
    assert set(result.keys()) == {"sql_query", "explanation", "tables_used", "conditions_applied"}


def test_config_error_is_handled_without_leaking_secrets(monkeypatch) -> None:
    def fake_generate_sql(schema_context: str, question: str) -> SQLGenerationResult:
        raise ConfigError("Missing GOOGLE_API_KEY=sk-secret-123")

    monkeypatch.setattr("text_to_sql_generator.pipeline._generate_sql_result", fake_generate_sql)

    result = generate_sql(SIMPLE_SCHEMA, "Show all users")

    assert result["sql_query"] == ""
    assert "sk-secret-123" not in str(result)
    assert set(result.keys()) == {"sql_query", "explanation", "tables_used", "conditions_applied"}


def test_no_extra_output_fields_are_returned(monkeypatch) -> None:
    monkeypatch.setattr(
        "text_to_sql_generator.pipeline._generate_sql_result",
        lambda schema_context, question: SQLGenerationResult(
            sql_query="SELECT * FROM users;",
            explanation="Returns all users.",
            tables_used=["users"],
            conditions_applied=[],
        ),
    )

    result = generate_sql(SIMPLE_SCHEMA, "Show all users")

    assert list(result.keys()) == ["sql_query", "explanation", "tables_used", "conditions_applied"]
