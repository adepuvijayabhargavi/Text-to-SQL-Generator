"""Frontend tests using mocked Streamlit and mocked pipeline (no API calls)."""

from __future__ import annotations

from pathlib import Path

import pytest

import app as app_module


class FakeStreamlit:
    """Record Streamlit calls without starting a server."""

    def __init__(self, *, button_clicked: bool = True, with_copy_button: bool = False):
        self.calls: list[tuple[str, tuple, dict]] = []
        self.button_clicked = button_clicked
        self.schema = ""
        self.question = ""
        if with_copy_button:
            self.copy_button = self._record("copy_button")

    def _record(self, name: str):
        def _fn(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return None

        return _fn

    def __getattr__(self, name: str):
        if name == "copy_button":
            raise AttributeError("copy_button is not available in this Streamlit version")
        return self._record(name)

    def button(self, *args, **kwargs) -> bool:
        self.calls.append(("button", args, kwargs))
        return self.button_clicked

    def text_area(self, *args, **kwargs) -> str:
        self.calls.append(("text_area", args, kwargs))
        return self.schema

    def text_input(self, *args, **kwargs) -> str:
        self.calls.append(("text_input", args, kwargs))
        return self.question

    def names(self) -> list[str]:
        return [name for name, _, _ in self.calls]

    def first(self, name: str) -> tuple[tuple, dict]:
        for call_name, args, kwargs in self.calls:
            if call_name == name:
                return args, kwargs
        raise AssertionError(f"Expected Streamlit call {name!r} not found")


@pytest.fixture
def frontend(monkeypatch):
    def _setup(
        response=None,
        *,
        exception: Exception | None = None,
        button_clicked: bool = True,
        with_copy_button: bool = False,
        schema: str = "Table users(id, name, age, city)",
        question: str = "Show names of users older than 25",
    ) -> tuple[FakeStreamlit, list[tuple]]:
        fake = FakeStreamlit(
            button_clicked=button_clicked,
            with_copy_button=with_copy_button,
        )
        fake.schema = schema
        fake.question = question
        calls: list[tuple] = []

        def _generate_sql(schema_context: str, question_text: str):
            calls.append((schema_context, question_text))
            if exception is not None:
                raise exception
            return response

        monkeypatch.setattr(app_module, "st", fake)
        monkeypatch.setattr(app_module, "generate_sql", _generate_sql)
        return fake, calls

    return _setup


def test_normalize_result_enforces_exact_four_fields() -> None:
    normalized = app_module._normalize_result(
        {
            "sql_query": "SELECT name FROM users;",
            "explanation": "Returns names.",
            "tables_used": ["users"],
            "conditions_applied": [],
            "extra_field": "ignored",
        }
    )
    assert set(normalized.keys()) == set(app_module.REQUIRED_FIELDS)
    assert "extra_field" not in normalized

    fallback = app_module._normalize_result("bad response")
    assert set(fallback.keys()) == set(app_module.REQUIRED_FIELDS)
    assert fallback["sql_query"] == ""
    assert fallback["tables_used"] == []
    assert fallback["conditions_applied"] == []


def test_main_renders_valid_generation(frontend) -> None:
    expected = {
        "sql_query": "SELECT name FROM users WHERE age > 25;",
        "explanation": "Returns the names of users older than 25.",
        "tables_used": ["users"],
        "conditions_applied": ["age > 25"],
    }
    fake, calls = frontend(expected)

    app_module.main()

    assert calls == [("Table users(id, name, age, city)", "Show names of users older than 25")]
    assert "set_page_config" in fake.names()
    assert fake.first("title")[0] == ("AI-Powered Text-to-SQL Generator",)
    assert fake.first("text_area")[1]["height"] == 260
    assert fake.first("button")[0] == ("Generate SQL",)
    assert fake.first("code")[0] == (expected["sql_query"],)
    assert fake.first("code")[1]["language"] == "sql"
    assert ("write", (expected["explanation"],), {}) in fake.calls
    assert ("write", ("users",), {}) in fake.calls
    assert ("write", ("age > 25",), {}) in fake.calls
    assert "warning" not in fake.names()
    assert "error" not in fake.names()
    assert "Use the copy icon" in fake.first("caption")[0][0]


def test_main_renders_copy_button_when_supported(frontend) -> None:
    sql = "SELECT name FROM users;"
    fake, _ = frontend(
        {
            "sql_query": sql,
            "explanation": "Returns names.",
            "tables_used": ["users"],
            "conditions_applied": [],
        },
        with_copy_button=True,
    )

    app_module.main()

    assert fake.first("copy_button")[0] == (sql,)
    assert fake.first("copy_button")[1]["label"] == "Copy SQL"


def test_main_renders_safety_refusal(frontend) -> None:
    refusal = {
        "sql_query": "",
        "explanation": (
            "Cannot generate SQL because the meaning of 'recent' is not defined in the "
            "supplied database context."
        ),
        "tables_used": [],
        "conditions_applied": [],
    }
    fake, _ = frontend(refusal, question="Show recent users")

    app_module.main()

    assert fake.first("warning")[0][0].startswith("Safety refusal:")
    assert "recent" in fake.first("warning")[0][0]
    assert "code" not in fake.names()
    assert "copy_button" not in fake.names()
    assert "error" not in fake.names()


def test_main_renders_generic_error_without_exposing_secrets(frontend) -> None:
    dummy_secret = "dummy-secret-never-display"
    fake, _ = frontend(
        exception=RuntimeError(f"provider failed with {dummy_secret}"),
    )

    app_module.main()

    assert fake.first("error")[0] == (app_module._SAFE_ERROR_MESSAGE,)
    assert dummy_secret not in repr(fake.calls)
    assert "Traceback" not in repr(fake.calls)
    assert "code" not in fake.names()


def test_no_button_click_does_not_call_pipeline(frontend) -> None:
    fake, calls = frontend(
        {
            "sql_query": "SELECT name FROM users;",
            "explanation": "Returns names.",
            "tables_used": ["users"],
            "conditions_applied": [],
        },
        button_clicked=False,
    )

    app_module.main()

    assert calls == []
    assert "code" not in fake.names()
    assert "warning" not in fake.names()
    assert "error" not in fake.names()


def test_frontend_never_executes_sql_or_reads_secrets() -> None:
    source = Path("app.py").read_text(encoding="utf-8").lower()
    for forbidden in (
        "sqlite3", "psycopg", "pyodbc", "sqlalchemy", "create_engine",
        "subprocess", "os.environ", "getenv", "google_api_key", ".execute(",
    ):
        assert forbidden not in source
