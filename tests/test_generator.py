"""Unit tests for SQL generation logic (LLM mocked)."""

from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableLambda

from text_to_sql_generator.generator import GenerationError, generate_sql
from text_to_sql_generator.schemas import SQLGenerationResult


SIMPLE_SCHEMA = "Table users(id, name, age, city)"


class FakeLLM:
    """Fake chat model that records structured-output usage."""

    def __init__(self, response=None, *, raise_error: Exception | None = None):
        self.response = response
        self.raise_error = raise_error
        self.called = False
        self.bound_schema = None
        self.invocations = []

    def with_structured_output(self, schema):
        self.bound_schema = schema

        def _invoke(inputs):
            self.called = True
            self.invocations.append(inputs)
            if self.raise_error is not None:
                raise self.raise_error
            return self.response

        return RunnableLambda(_invoke)


def test_successful_sql_generation() -> None:
    llm = FakeLLM(
        response=SQLGenerationResult(
            sql_query="SELECT * FROM users WHERE age > 25;",
            explanation="Retrieves users older than 25.",
            tables_used=["users"],
            conditions_applied=["age > 25"],
        )
    )

    result = generate_sql(SIMPLE_SCHEMA, "Show all users older than 25", llm=llm)

    assert llm.called is True
    assert llm.bound_schema is SQLGenerationResult
    assert result.sql_query == "SELECT * FROM users WHERE age > 25;"
    assert result.explanation == "Retrieves users older than 25."
    assert result.tables_used == ["users"]
    assert result.conditions_applied == ["age > 25"]


def test_structured_output_contains_exact_four_fields() -> None:
    llm = FakeLLM(
        response={
            "sql_query": "SELECT name FROM users;",
            "explanation": "Retrieves user names.",
            "tables_used": ["users"],
            "conditions_applied": [],
        }
    )

    result = generate_sql(SIMPLE_SCHEMA, "Show user names", llm=llm)

    assert set(result.model_dump().keys()) == {
        "sql_query",
        "explanation",
        "tables_used",
        "conditions_applied",
    }


def test_missing_schema_handled_without_llm_call() -> None:
    llm = FakeLLM(response={"sql_query": "SELECT 1;", "explanation": "x", "tables_used": [], "conditions_applied": []})

    result = generate_sql("   ", "Show all users", llm=llm)

    assert llm.called is False
    assert result.sql_query == ""
    assert result.tables_used == []
    assert result.conditions_applied == []
    assert "schema" in result.explanation.lower()


def test_empty_question_handled_without_llm_call() -> None:
    llm = FakeLLM(response={"sql_query": "SELECT 1;", "explanation": "x", "tables_used": [], "conditions_applied": []})

    result = generate_sql(SIMPLE_SCHEMA, "   ", llm=llm)

    assert llm.called is False
    assert result.sql_query == ""
    assert "question" in result.explanation.lower()


def test_ambiguous_request_handled_safely_without_llm_call() -> None:
    llm = FakeLLM(response={"sql_query": "SELECT * FROM users;", "explanation": "x", "tables_used": ["users"], "conditions_applied": []})

    result = generate_sql(SIMPLE_SCHEMA, "Show recent users", llm=llm)

    assert llm.called is False
    assert result.sql_query == ""
    assert result.tables_used == []
    assert result.conditions_applied == []
    assert "recent" in result.explanation.lower()


def test_unknown_table_generated_by_model_is_rejected() -> None:
    llm = FakeLLM(
        response=SQLGenerationResult(
            sql_query="SELECT * FROM orders;",
            explanation="Gets orders.",
            tables_used=["orders"],
            conditions_applied=[],
        )
    )

    result = generate_sql(SIMPLE_SCHEMA, "Show all orders", llm=llm)

    assert llm.called is True
    assert result.sql_query == ""
    assert result.tables_used == []
    assert "not grounded" in result.explanation.lower()


def test_unknown_column_generated_by_model_is_rejected() -> None:
    llm = FakeLLM(
        response=SQLGenerationResult(
            sql_query="SELECT email FROM users;",
            explanation="Gets emails.",
            tables_used=["users"],
            conditions_applied=[],
        )
    )

    result = generate_sql(SIMPLE_SCHEMA, "Show user emails", llm=llm)

    assert llm.called is True
    assert result.sql_query == ""
    assert "email" in result.explanation.lower()


def test_model_exception_handled_correctly() -> None:
    llm = FakeLLM(raise_error=RuntimeError("provider failure"))

    with pytest.raises(GenerationError) as exc_info:
        generate_sql(SIMPLE_SCHEMA, "Show all users older than 25", llm=llm)

    assert "Failed to generate SQL from the language model." in str(exc_info.value)
    assert "provider failure" not in str(exc_info.value)


def test_malformed_model_response_handled_correctly() -> None:
    llm = FakeLLM(response="not a structured result")

    with pytest.raises(GenerationError) as exc_info:
        generate_sql(SIMPLE_SCHEMA, "Show all users older than 25", llm=llm)

    assert "malformed" in str(exc_info.value).lower()
