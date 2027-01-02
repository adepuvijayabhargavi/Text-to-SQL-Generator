"""Mocked tests for optional Langfuse observability (no external calls)."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator, Mapping

import pytest
from langchain_core.runnables import RunnableLambda

from text_to_sql_generator import generator as generator_module
from text_to_sql_generator import observability
from text_to_sql_generator import pipeline as pipeline_module
from text_to_sql_generator.pipeline import generate_sql
from text_to_sql_generator.schemas import SQLGenerationResult

SIMPLE_SCHEMA = "Table users(id, name, age, city)"
REQUIRED_FIELDS = {"sql_query", "explanation", "tables_used", "conditions_applied"}
LANGFUSE_ENV_VARS = (
    "LANGFUSE_ENABLED",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "REDIS_URL",
)


class FakeLLM:
    def __init__(self, response, *, model_name: str = "gemini-test-model"):
        self.response = response
        self.model = model_name

    def with_structured_output(self, schema):
        return RunnableLambda(lambda _inputs: self.response)


class FakeTracer(observability.Tracer):
    def __init__(self, *, fail: bool = False):
        self.spans: list[observability.SpanContext] = []
        self.flush_count = 0
        self.fail = fail

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        metadata: Mapping[str, object] | None = None,
    ) -> Iterator[observability.SpanContext]:
        if self.fail:
            raise RuntimeError("tracing unavailable")
        ctx = observability.SpanContext(name=name, metadata=observability.sanitize_metadata(metadata))
        self.spans.append(ctx)
        try:
            yield ctx
        finally:
            ctx.metadata.setdefault("status", "ok")
            ctx.metadata["duration_ms"] = 1.0

    def flush(self) -> None:
        self.flush_count += 1
        if self.fail:
            raise RuntimeError("flush unavailable")


class FakeLangfuseClient:
    def __init__(self, *, fail: bool = False, **_kwargs):
        self.fail = fail
        self.recorded: list[dict[str, object]] = []
        self.updates: list[dict[str, object]] = []
        self.ended = 0
        self.flushed = 0

    def start_as_current_observation(self, *, name: str, metadata: dict[str, object] | None = None):
        self.recorded.append({"name": name, "metadata": dict(metadata or {})})
        if self.fail:
            raise RuntimeError("span creation failed")

        client = self

        class _CM:
            def __enter__(self_):
                return self_

            def __exit__(self_, exc_type, exc, tb):
                return False

            def update(self_, *, metadata: dict[str, object]):
                client.updates.append(dict(metadata))

        return _CM()

    def flush(self):
        self.flushed += 1


@pytest.fixture
def clean_langfuse_env(monkeypatch):
    for name in LANGFUSE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    observability.reset_tracer()


def test_load_settings_none_when_unconfigured(clean_langfuse_env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    assert observability.load_langfuse_settings(dotenv_path=str(tmp_path / "nonexistent.env")) is None


def test_load_settings_none_when_disabled(clean_langfuse_env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test-123456")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test-123456")
    assert observability.load_langfuse_settings(dotenv_path=str(tmp_path / "nonexistent.env")) is None


def test_load_settings_ignores_placeholder_credentials(clean_langfuse_env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "your_langfuse_public_key_here")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "your_langfuse_secret_key_here")
    assert observability.load_langfuse_settings(dotenv_path=str(tmp_path / "nonexistent.env")) is None


def test_load_settings_reads_env_and_hides_secrets_in_repr(clean_langfuse_env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-123456")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-abcdef123456")
    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.example.com")
    settings = observability.load_langfuse_settings(dotenv_path=str(tmp_path / "nonexistent.env"))

    assert settings is not None
    assert settings.public_key == "pk-lf-123456"
    assert settings.host == "https://langfuse.example.com"
    assert "pk-lf-123456" not in repr(settings)
    assert "sk-lf-abcdef123456" not in repr(settings)


def test_sanitize_metadata_uses_allowlist_and_redacts_secrets(clean_langfuse_env, monkeypatch) -> None:
    secret = "super-secret-api-key-value"
    monkeypatch.setenv("GOOGLE_API_KEY", secret)
    metadata = {
        "operation": "generate_sql",
        "status": "ok",
        "model": f"model-{secret}",
        "schema_context": "Table users(id, name)",
        "question": "Show all users",
        "authorization": "Bearer abc123def456",
    }
    safe = observability.sanitize_metadata(metadata)

    assert set(safe.keys()) == {"operation", "status", "model"}
    assert secret not in json.dumps(safe)
    assert "Table users" not in json.dumps(safe)
    assert "Show all users" not in json.dumps(safe)


def test_redact_secrets_handles_patterns(clean_langfuse_env, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "env-secret-value-123")
    text = "failed with env-secret-value-123 sk-abcdef123456 Bearer tokenvalue123"
    redacted = observability.redact_secrets(text)

    assert "env-secret-value-123" not in redacted
    assert "sk-abcdef123456" not in redacted
    assert "Bearer tokenvalue123" not in redacted
    assert redacted.count("[REDACTED]") == 3


def test_pipeline_without_langfuse_runs_normally(clean_langfuse_env, monkeypatch) -> None:
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    assert isinstance(observability.get_tracer(), observability.NoOpTracer)
    monkeypatch.setattr(
        generator_module,
        "build_llm",
        lambda: FakeLLM(
            SQLGenerationResult(
                sql_query="SELECT name FROM users WHERE age > 25;",
                explanation="Returns names of users older than 25.",
                tables_used=["users"],
                conditions_applied=["age > 25"],
            )
        ),
    )

    result = generate_sql(SIMPLE_SCHEMA, "Show names of users older than 25")

    assert set(result.keys()) == REQUIRED_FIELDS
    assert result["sql_query"] == "SELECT name FROM users WHERE age > 25;"


def test_pipeline_configured_records_safe_spans(clean_langfuse_env, monkeypatch) -> None:
    fake = FakeTracer()
    monkeypatch.setattr(observability, "get_tracer", lambda: fake)
    monkeypatch.setattr(
        generator_module,
        "build_llm",
        lambda: FakeLLM(
            SQLGenerationResult(
                sql_query="SELECT name FROM users WHERE age > 25;",
                explanation="Returns names of users older than 25.",
                tables_used=["users"],
                conditions_applied=["age > 25"],
            )
        ),
    )

    result = generate_sql(SIMPLE_SCHEMA, "Show names of users older than 25")

    assert set(result.keys()) == REQUIRED_FIELDS
    assert result["sql_query"] == "SELECT name FROM users WHERE age > 25;"
    names = [ctx.name for ctx in fake.spans]
    assert names == [
        "text_to_sql.generate_sql",
        "input_validation",
        "preflight_validation",
        "llm_generation",
        "post_validation",
        "post_validation",
        "final_safety_validation",
    ]
    root = fake.spans[0]
    assert root.metadata["operation"] == "generate_sql"
    assert root.metadata["status"] == "ok"
    assert "duration_ms" in root.metadata
    assert root.metadata["model"] == "gemini-test-model"
    assert root.metadata["sql_generated"] is True
    assert root.metadata["refused"] is False
    assert root.metadata["schema_length"] == len(SIMPLE_SCHEMA)
    assert fake.flush_count == 1

    serialized = json.dumps([ctx.metadata for ctx in fake.spans])
    assert SIMPLE_SCHEMA not in serialized
    assert "Show names of users older than 25" not in serialized


def test_tracing_failure_does_not_break_generation(clean_langfuse_env, monkeypatch) -> None:
    fake = FakeTracer(fail=True)
    monkeypatch.setattr(observability, "get_tracer", lambda: fake)
    monkeypatch.setattr(
        generator_module,
        "build_llm",
        lambda: FakeLLM(
            SQLGenerationResult(
                sql_query="SELECT name FROM users;",
                explanation="Returns names.",
                tables_used=["users"],
                conditions_applied=[],
            )
        ),
    )

    result = generate_sql(SIMPLE_SCHEMA, "Show names of users")

    assert set(result.keys()) == REQUIRED_FIELDS
    assert result["sql_query"] == "SELECT name FROM users;"
    assert result["tables_used"] == ["users"]


def test_langfuse_client_failure_is_non_fatal(clean_langfuse_env, monkeypatch) -> None:
    settings = observability.LangfuseSettings(
        public_key="pk-lf-123456",
        secret_key="sk-lf-abcdef123456",
        host="https://langfuse.example.com",
    )

    def _broken_factory(**_kwargs):
        raise RuntimeError("network unavailable")

    tracer = observability.LangfuseTracer(settings, client_factory=_broken_factory)
    with tracer.span("test_span", {"operation": "generate_sql"}) as ctx:
        ctx.metadata["status"] = "ok"
    tracer.flush()

    assert ctx.metadata["status"] == "ok"
    assert "duration_ms" in ctx.metadata


def test_langfuse_adapter_swallows_span_errors(clean_langfuse_env) -> None:
    client = FakeLangfuseClient(fail=True)
    adapter = observability._LangfuseSpanAdapter(client, "test_span", {"operation": "generate_sql"})

    with adapter as ctx:
        ctx.metadata["status"] = "ok"

    assert ctx.metadata["status"] == "ok"
    assert "duration_ms" in ctx.metadata


def test_trace_metadata_excludes_secrets_and_sensitive_input(clean_langfuse_env, monkeypatch) -> None:
    api_secret = "google-secret-sentinel-987"
    lf_secret = "langfuse-secret-sentinel-654"
    sensitive_schema = "Table sensitive_marker_users(id, name)"
    sensitive_question = "Show sensitive_marker_question rows"

    monkeypatch.setenv("GOOGLE_API_KEY", api_secret)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", lf_secret)
    settings = observability.LangfuseSettings(
        public_key="pk-lf-123456",
        secret_key=lf_secret,
        host="https://langfuse.example.com",
    )
    client = FakeLangfuseClient()
    tracer = observability.LangfuseTracer(settings, client_factory=lambda **_kwargs: client)
    monkeypatch.setattr(observability, "get_tracer", lambda: tracer)
    monkeypatch.setattr(
        generator_module,
        "build_llm",
        lambda: FakeLLM(
            SQLGenerationResult(
                sql_query="SELECT name FROM sensitive_marker_users;",
                explanation="Returns names.",
                tables_used=["sensitive_marker_users"],
                conditions_applied=[],
            )
        ),
    )

    result = generate_sql(sensitive_schema, sensitive_question)

    assert set(result.keys()) == REQUIRED_FIELDS
    assert client.flushed == 1
    assert client.recorded
    captured = json.dumps(client.recorded + client.updates)
    assert api_secret not in captured
    assert lf_secret not in captured
    assert "sensitive_marker_users" not in captured
    assert "sensitive_marker_question" not in captured


def test_redact_secrets_redacts_redis_url_and_embedded_password(clean_langfuse_env, monkeypatch) -> None:
    redis_url = "redis://default:super-secret-pass@redis.example.com:6379/0"
    monkeypatch.setenv("REDIS_URL", redis_url)

    redacted = observability.redact_secrets(f"cache failed for {redis_url}")

    assert redis_url not in redacted
    assert "super-secret-pass" not in redacted
    assert "redis.example.com" not in redacted


def test_final_safety_validation_span_records_destructive_refusal_safely(clean_langfuse_env, monkeypatch) -> None:
    fake = FakeTracer()
    monkeypatch.setattr(observability, "get_tracer", lambda: fake)
    schema = "CREATE TABLE employees (id INT PRIMARY KEY, salary DECIMAL(10,2));"
    question = "Delete all records from the employees table."
    monkeypatch.setattr(
        generator_module,
        "build_llm",
        lambda: FakeLLM(
            SQLGenerationResult(
                sql_query="DELETE FROM employees;",
                explanation="Deletes all employees.",
                tables_used=["employees"],
                conditions_applied=[],
            )
        ),
    )

    result = generate_sql(schema, question)

    assert set(result.keys()) == REQUIRED_FIELDS
    assert result["sql_query"] == ""
    safety = [ctx for ctx in fake.spans if ctx.name == "final_safety_validation"]
    assert len(safety) == 1
    assert safety[0].metadata["status"] == "ok"
    assert safety[0].metadata["refused"] is True
    assert safety[0].metadata["sql_generated"] is False
    assert fake.spans[0].metadata["refused"] is True
    assert fake.flush_count == 1

    serialized = json.dumps([ctx.metadata for ctx in fake.spans])
    assert "DELETE FROM employees" not in serialized
    assert "employees" not in serialized
    assert question not in serialized


def test_cache_lookup_and_final_safety_validation_spans_are_safe(clean_langfuse_env, monkeypatch) -> None:
    from text_to_sql_generator import cache as cache_module

    fake = FakeTracer()
    monkeypatch.setattr(observability, "get_tracer", lambda: fake)
    monkeypatch.setattr(
        generator_module,
        "build_llm",
        lambda: (_ for _ in ()).throw(AssertionError("cache hit should skip generation")),
    )

    class _FakeCache:
        available = True

        def get(self, _key):
            return json.dumps({
                "sql_query": "SELECT name FROM users;",
                "explanation": "Returns names.",
                "tables_used": ["users"],
                "conditions_applied": [],
            })

        def set(self, _key, _value):
            return True

    monkeypatch.setattr(cache_module, "get_cache", lambda: _FakeCache())

    result = generate_sql(SIMPLE_SCHEMA, "Show names of users")

    assert set(result.keys()) == REQUIRED_FIELDS
    assert result["sql_query"] == "SELECT name FROM users;"
    names = [ctx.name for ctx in fake.spans]
    assert "cache_lookup" in names
    assert "final_safety_validation" in names
    assert "cache_write" not in names
    lookup = next(ctx for ctx in fake.spans if ctx.name == "cache_lookup")
    assert lookup.metadata["status"] == "hit"
    safety = next(ctx for ctx in fake.spans if ctx.name == "final_safety_validation")
    assert safety.metadata["refused"] is False
    assert fake.spans[0].metadata["cache_status"] == "hit"
    assert fake.flush_count == 1

    serialized = json.dumps([ctx.metadata for ctx in fake.spans])
    assert "SELECT name FROM users" not in serialized
    assert SIMPLE_SCHEMA not in serialized
    assert "Show names of users" not in serialized


def test_pipeline_error_log_sanitization_redacts_all_secrets(clean_langfuse_env, monkeypatch) -> None:
    google_key = "google-sentinel-key-123"
    langfuse_secret = "sk-lf-sentinel-secret-456"
    redis_url = "redis://default:redis-sentinel-pass@redis.internal:6379/0"
    monkeypatch.setenv("GOOGLE_API_KEY", google_key)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", langfuse_secret)
    monkeypatch.setenv("REDIS_URL", redis_url)

    cause = RuntimeError(f"cause: {redis_url}")
    exc = RuntimeError(f"failed with {google_key} and {langfuse_secret}")
    exc.__cause__ = cause
    sanitized = pipeline_module._sanitize_error(exc)

    assert google_key not in sanitized
    assert langfuse_secret not in sanitized
    assert redis_url not in sanitized
    assert "redis-sentinel-pass" not in sanitized
    assert "RuntimeError" in sanitized
