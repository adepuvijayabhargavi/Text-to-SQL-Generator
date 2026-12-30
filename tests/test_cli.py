"""Unit tests for the CLI (pipeline mocked)."""

from __future__ import annotations

import json

from text_to_sql_generator import cli


SIMPLE_SCHEMA = "Table users(id, name, age, city)"


def test_valid_command_line_input(monkeypatch, capsys) -> None:
    def fake_generate_sql(schema_context: str, question: str) -> dict[str, object]:
        assert schema_context == SIMPLE_SCHEMA
        assert question == "Show all users older than 25"
        return {
            "sql_query": "SELECT * FROM users WHERE age > 25;",
            "explanation": "Retrieves users older than 25.",
            "tables_used": ["users"],
            "conditions_applied": ["age > 25"],
        }

    monkeypatch.setattr(cli, "generate_sql", fake_generate_sql)

    exit_code = cli.main(["--schema", SIMPLE_SCHEMA, "--question", "Show all users older than 25"])

    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert exit_code == 0
    assert result["sql_query"] == "SELECT * FROM users WHERE age > 25;"
    assert result["explanation"] == "Retrieves users older than 25."
    assert result["tables_used"] == ["users"]
    assert result["conditions_applied"] == ["age > 25"]


def test_interactive_input(monkeypatch, capsys) -> None:
    inputs = iter([SIMPLE_SCHEMA, "Show all users older than 25"])

    def fake_input(prompt: str) -> str:
        return next(inputs)

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(
        cli,
        "generate_sql",
        lambda schema_context, question: {
            "sql_query": "SELECT * FROM users WHERE age > 25;",
            "explanation": "Retrieves users older than 25.",
            "tables_used": ["users"],
            "conditions_applied": ["age > 25"],
        },
    )

    exit_code = cli.main([])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert result["tables_used"] == ["users"]


def test_proper_json_output(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "generate_sql",
        lambda schema_context, question: {
            "sql_query": "SELECT * FROM users;",
            "explanation": "Returns all users.",
            "tables_used": ["users"],
            "conditions_applied": [],
        },
    )

    exit_code = cli.main(["--schema", SIMPLE_SCHEMA, "--question", "Show all users"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert output.strip().startswith("{")
    parsed = json.loads(output)
    assert isinstance(parsed, dict)


def test_missing_schema(monkeypatch, capsys) -> None:
    def fake_generate_sql(schema_context: str, question: str) -> dict[str, object]:
        assert schema_context == "   "
        assert question == "Show all users"
        return {
            "sql_query": "",
            "explanation": "Cannot generate SQL because no database schema context was provided.",
            "tables_used": [],
            "conditions_applied": [],
        }

    monkeypatch.setattr(cli, "generate_sql", fake_generate_sql)

    exit_code = cli.main(["--schema", "   ", "--question", "Show all users"])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert result["sql_query"] == ""
    assert "schema" in result["explanation"].lower()


def test_empty_question(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "generate_sql",
        lambda schema_context, question: {
            "sql_query": "",
            "explanation": "Cannot generate SQL because no natural-language question was provided.",
            "tables_used": [],
            "conditions_applied": [],
        },
    )

    exit_code = cli.main(["--schema", SIMPLE_SCHEMA, "--question", "   "])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert result["sql_query"] == ""
    assert "question" in result["explanation"].lower()


def test_error_handling_without_leaking_secrets(monkeypatch, capsys) -> None:
    def fake_generate_sql(schema_context: str, question: str) -> dict[str, object]:
        raise RuntimeError("boom sk-secret-123")

    monkeypatch.setattr(cli, "generate_sql", fake_generate_sql)

    exit_code = cli.main(["--schema", SIMPLE_SCHEMA, "--question", "Show all users"])

    output = capsys.readouterr().out
    result = json.loads(output)
    assert exit_code == 1
    assert result["sql_query"] == ""
    assert result["tables_used"] == []
    assert result["conditions_applied"] == []
    assert "sk-secret-123" not in output
    assert "Traceback" not in output


def test_exactly_four_output_fields(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "generate_sql",
        lambda schema_context, question: {
            "sql_query": "SELECT * FROM users;",
            "explanation": "Returns all users.",
            "tables_used": ["users"],
            "conditions_applied": [],
            "extra": "should not appear",
        },
    )

    exit_code = cli.main(["--schema", SIMPLE_SCHEMA, "--question", "Show all users"])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert list(result.keys()) == ["sql_query", "explanation", "tables_used", "conditions_applied"]
