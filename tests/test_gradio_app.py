"""Gradio frontend tests (mocked pipeline, no API calls)."""

from __future__ import annotations

from pathlib import Path

import pytest

import gradio_app


def test_normalize_result_enforces_exact_four_fields() -> None:
    normalized = gradio_app._normalize_result(
        {
            "sql_query": "SELECT name FROM users;",
            "explanation": "Returns names.",
            "tables_used": ["users"],
            "conditions_applied": [],
            "extra_field": "ignored",
        }
    )
    assert set(normalized.keys()) == set(gradio_app.REQUIRED_FIELDS)
    assert "extra_field" not in normalized

    fallback = gradio_app._normalize_result("bad response")
    assert set(fallback.keys()) == set(gradio_app.REQUIRED_FIELDS)
    assert fallback["sql_query"] == ""
    assert fallback["tables_used"] == []
    assert fallback["conditions_applied"] == []


def test_generate_sql_response_success(monkeypatch) -> None:
    captured = {}

    def fake_generate_sql(schema_context: str, question: str):
        captured["args"] = (schema_context, question)
        return {
            "sql_query": "SELECT name FROM users WHERE age > 25;",
            "explanation": "Returns names of users older than 25.",
            "tables_used": ["users"],
            "conditions_applied": ["age > 25"],
        }

    monkeypatch.setattr(gradio_app, "generate_sql", fake_generate_sql)

    status, sql_query, explanation, tables, conditions = gradio_app.generate_sql_response(
        "Table users(id, name, age, city)",
        "Show names of users older than 25",
    )

    assert captured["args"] == ("Table users(id, name, age, city)", "Show names of users older than 25")
    assert status == "SQL generated successfully."
    assert sql_query == "SELECT name FROM users WHERE age > 25;"
    assert explanation == "Returns names of users older than 25."
    assert tables == "users"
    assert conditions == "age > 25"


def test_generate_sql_response_safe_refusal(monkeypatch) -> None:
    monkeypatch.setattr(
        gradio_app,
        "generate_sql",
        lambda schema_context, question: {
            "sql_query": "",
            "explanation": "Cannot generate SQL because the meaning of 'recent' is not defined in the supplied database context.",
            "tables_used": [],
            "conditions_applied": [],
        },
    )

    status, sql_query, explanation, tables, conditions = gradio_app.generate_sql_response(
        "Table users(id, name, created_at)",
        "Show recent users",
    )

    assert status.startswith("Safety refusal:")
    assert "recent" in status
    assert sql_query == ""
    assert "recent" in explanation
    assert tables == "None"
    assert conditions == "None"


def test_generate_sql_response_handles_exception_without_leaking_secrets(monkeypatch) -> None:
    secret = "dummy-secret-never-display"

    def fake_generate_sql(schema_context: str, question: str):
        raise RuntimeError(f"provider failed with {secret}")

    monkeypatch.setattr(gradio_app, "generate_sql", fake_generate_sql)

    status, sql_query, explanation, tables, conditions = gradio_app.generate_sql_response(
        "Table users(id, name)",
        "Show users",
    )

    combined = " ".join([status, sql_query, explanation, tables, conditions])
    assert status.startswith("Safety refusal:")
    assert explanation == gradio_app._SAFE_ERROR_MESSAGE
    assert sql_query == ""
    assert secret not in combined
    assert "Traceback" not in combined


def test_build_demo_wires_click() -> None:
    demo = gradio_app.build_demo()
    block_functions = (
        demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    )
    assert any(fn.fn is gradio_app.generate_sql_response for fn in block_functions)



def test_gradio_app_never_executes_sql_or_reads_secrets() -> None:
    source = Path("gradio_app.py").read_text(encoding="utf-8").lower()
    for forbidden in (
        "sqlite3", "psycopg", "pyodbc", "sqlalchemy", "create_engine",
        "subprocess", "os.environ", "getenv", "google_api_key", ".execute(",
    ):
        assert forbidden not in source
