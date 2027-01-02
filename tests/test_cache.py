"""Mocked tests for optional Redis caching (no real Redis server or network)."""

from __future__ import annotations

import builtins
import json
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest

from text_to_sql_generator import cache as cache_module
from text_to_sql_generator import observability
from text_to_sql_generator import pipeline as pipeline_module
from text_to_sql_generator.pipeline import generate_sql
from text_to_sql_generator.schemas import SQLGenerationResult
from text_to_sql_generator.validator import safe_refusal

SIMPLE_SCHEMA = "Table users(id, name, age, city)"
SIMPLE_QUESTION = "Show names of users older than 25"
GOOD_RESULT = {
    "sql_query": "SELECT name FROM users WHERE age > 25;",
    "explanation": "Returns the names of users older than 25.",
    "tables_used": ["users"],
    "conditions_applied": ["age > 25"],
}
GOOD_MODEL_RESULT = SQLGenerationResult.model_validate(GOOD_RESULT)
REQUIRED_FIELDS = set(GOOD_RESULT)
PASSWORD_SENTINEL = "redis-secret-password-9988"


class FakeRedis:
    def __init__(self, *, fail_get: bool = False, fail_set: bool = False, fail_connect: bool = False):
        self.store: dict[str, str] = {}
        self.get_keys: list[str] = []
        self.set_calls: list[tuple[str, str, int | None]] = []
        self.fail_get = fail_get
        self.fail_set = fail_set
        if fail_connect:
            raise ConnectionError(f"connect failed redis://:{PASSWORD_SENTINEL}@localhost:6379/0")

    def get(self, key: str) -> Any:
        self.get_keys.append(key)
        if self.fail_get:
            raise ConnectionError(f"read failed redis://:{PASSWORD_SENTINEL}@localhost:6379/0")
        return self.store.get(key)

    def set(self, key: str, value: str, *, ex: int | None = None) -> None:
        self.set_calls.append((key, value, ex))
        if self.fail_set:
            raise TimeoutError(f"write timeout redis://:{PASSWORD_SENTINEL}@localhost:6379/0")
        self.store[key] = value


class RecordingTracer(observability.Tracer):
    def __init__(self) -> None:
        self.spans: list[observability.SpanContext] = []

    @contextmanager
    def span(
        self,
        name: str,
        metadata: Mapping[str, object] | None = None,
    ) -> Iterator[observability.SpanContext]:
        ctx = observability.SpanContext(name=name, metadata=observability.sanitize_metadata(metadata))
        self.spans.append(ctx)
        yield ctx


@pytest.fixture(autouse=True)
def _clean_cache_state(monkeypatch):
    monkeypatch.delenv("REDIS_ENABLED", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("REDIS_TTL_SECONDS", raising=False)
    cache_module.reset_cache()
    yield
    cache_module.reset_cache()


def _install_cache(monkeypatch, fake: FakeRedis, *, ttl: int = 3600) -> None:
    monkeypatch.setenv("REDIS_ENABLED", "true")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("REDIS_TTL_SECONDS", str(ttl))
    settings = cache_module.load_cache_settings()
    cache = cache_module.RedisCache(settings, backend_factory=lambda **_kwargs: fake)
    monkeypatch.setattr(cache_module, "get_cache", lambda: cache)


def test_load_cache_settings_disabled_by_default() -> None:
    settings = cache_module.load_cache_settings()
    assert settings.enabled is False
    assert settings.url == ""
    assert settings.ttl_seconds == cache_module.DEFAULT_TTL_SECONDS


def test_load_cache_settings_enabled_with_ttl(monkeypatch) -> None:
    monkeypatch.setenv("REDIS_ENABLED", "true")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/2")
    monkeypatch.setenv("REDIS_TTL_SECONDS", "90")
    settings = cache_module.load_cache_settings()
    assert settings.enabled is True
    assert settings.url == "redis://localhost:6379/2"
    assert settings.ttl_seconds == 90
    assert settings.url not in repr(settings)


@pytest.mark.parametrize(
    ("enabled", "url", "ttl"),
    [
        ("false", "redis://localhost:6379/0", "3600"),
        ("true", "", "3600"),
        ("true", "redis://your_redis_password_here@localhost:6379/0", "3600"),
        ("true", "redis://localhost:6379/0", "abc"),
        ("true", "redis://localhost:6379/0", "0"),
        ("true", "redis://localhost:6379/0", "-5"),
    ],
)
def test_load_cache_settings_disables_invalid_config(monkeypatch, enabled: str, url: str, ttl: str) -> None:
    monkeypatch.setenv("REDIS_ENABLED", enabled)
    monkeypatch.setenv("REDIS_URL", url)
    monkeypatch.setenv("REDIS_TTL_SECONDS", ttl)
    settings = cache_module.load_cache_settings()
    assert settings.enabled is False


def test_build_cache_key_is_deterministic_and_normalizes_inputs() -> None:
    first = cache_module.build_cache_key(
        "  Table   users(id, name, age)\r\n ",
        "  SHOW   names   OF users  ",
        "gemini-test",
    )
    second = cache_module.build_cache_key(
        "Table users(id, name, age)",
        "show names of users",
        "gemini-test",
    )
    assert first == second
    assert first.startswith("t2sql:v1:")
    assert len(first.split(":")[-1]) == 64


def test_build_cache_key_changes_when_schema_question_model_or_versions_change(monkeypatch) -> None:
    original_prompt_version = cache_module.PROMPT_VERSION
    original_rules_version = cache_module.RULES_VERSION
    original_validator_version = cache_module.VALIDATOR_VERSION
    base = cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, "model-a")
    assert base != cache_module.build_cache_key("Table users(id, name)", SIMPLE_QUESTION, "model-a")
    assert base != cache_module.build_cache_key(SIMPLE_SCHEMA, "Show all users", "model-a")
    assert base != cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, "model-b")
    assert base != cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, "model-a", prompt_version="99")
    assert base != cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, "model-a", rules_version="99")
    assert base != cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, "model-a", validator_version="99")

    monkeypatch.setattr(cache_module, "PROMPT_VERSION", "99")
    assert base != cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, "model-a")
    monkeypatch.setattr(cache_module, "PROMPT_VERSION", original_prompt_version)
    monkeypatch.setattr(cache_module, "RULES_VERSION", "99")
    assert base != cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, "model-a")
    monkeypatch.setattr(cache_module, "RULES_VERSION", original_rules_version)
    monkeypatch.setattr(cache_module, "VALIDATOR_VERSION", "99")
    assert base != cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, "model-a")
    monkeypatch.setattr(cache_module, "VALIDATOR_VERSION", original_validator_version)


def test_build_cache_key_excludes_secrets_and_credentials(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", PASSWORD_SENTINEL)
    monkeypatch.setenv("REDIS_URL", f"redis://:{PASSWORD_SENTINEL}@localhost:6379/0")
    key = cache_module.build_cache_key(
        f"{SIMPLE_SCHEMA} -- {PASSWORD_SENTINEL}",
        f"{SIMPLE_QUESTION} {PASSWORD_SENTINEL}",
        f"model-{PASSWORD_SENTINEL}",
    )
    assert PASSWORD_SENTINEL not in key
    assert "redis://" not in key


def test_validate_cached_payload_rejects_malformed_and_unsafe_entries() -> None:
    assert cache_module.validate_cached_payload(json.dumps(GOOD_RESULT), SIMPLE_SCHEMA) == GOOD_RESULT
    assert cache_module.validate_cached_payload("not json", SIMPLE_SCHEMA) is None
    assert cache_module.validate_cached_payload(None, SIMPLE_SCHEMA) is None
    assert cache_module.validate_cached_payload([], SIMPLE_SCHEMA) is None
    assert cache_module.validate_cached_payload({**GOOD_RESULT, "extra": "x"}, SIMPLE_SCHEMA) is None
    assert cache_module.validate_cached_payload({**GOOD_RESULT, "sql_query": ""}, SIMPLE_SCHEMA) is None
    assert cache_module.validate_cached_payload(
        {**GOOD_RESULT, "sql_query": "DROP TABLE users;"}, SIMPLE_SCHEMA
    ) is None
    assert cache_module.validate_cached_payload(
        {**GOOD_RESULT, "sql_query": "SELECT * FROM users; DELETE FROM users;"}, SIMPLE_SCHEMA
    ) is None
    assert cache_module.validate_cached_payload(
        {**GOOD_RESULT, "sql_query": "SELECT * FROM secrets;"}, SIMPLE_SCHEMA
    ) is None
    assert cache_module.validate_cached_payload(
        {**GOOD_RESULT, "sql_query": "SELECT email FROM users;"}, SIMPLE_SCHEMA
    ) is None
    assert cache_module.validate_cached_payload(
        safe_refusal("Cannot generate SQL.").model_dump(), SIMPLE_SCHEMA
    ) is None


def test_is_cacheable_and_serialize_payload() -> None:
    assert cache_module.is_cacheable(GOOD_RESULT, SIMPLE_SCHEMA) is True
    assert cache_module.is_cacheable(GOOD_MODEL_RESULT, SIMPLE_SCHEMA) is True
    assert cache_module.is_cacheable(safe_refusal("Cannot generate SQL.").model_dump(), SIMPLE_SCHEMA) is False
    assert cache_module.is_cacheable({**GOOD_RESULT, "sql_query": "DROP TABLE users;"}, SIMPLE_SCHEMA) is False
    assert cache_module.is_cacheable({"bad": "payload"}, SIMPLE_SCHEMA) is False
    serialized = cache_module.serialize_payload(GOOD_RESULT, SIMPLE_SCHEMA)
    assert serialized is not None
    assert json.loads(serialized) == GOOD_RESULT


def test_cache_hit_returns_cached_result_without_generation(monkeypatch) -> None:
    fake = FakeRedis()
    key = cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, cache_module.get_model_identifier())
    fake.store[key] = json.dumps(GOOD_RESULT)
    _install_cache(monkeypatch, fake)

    def _unexpected_generation(*_args, **_kwargs):
        raise AssertionError("generation must not run on a valid cache hit")

    monkeypatch.setattr(pipeline_module, "_generate_sql_result", _unexpected_generation)

    result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)

    assert result == GOOD_RESULT
    assert len(fake.get_keys) == 1
    assert fake.set_calls == []


def test_cache_miss_generates_and_writes_with_configured_ttl(monkeypatch) -> None:
    fake = FakeRedis()
    _install_cache(monkeypatch, fake, ttl=42)
    calls: list[tuple[str, str]] = []

    def _fake_generation(schema_context: str, question: str) -> SQLGenerationResult:
        calls.append((schema_context, question))
        return GOOD_MODEL_RESULT

    monkeypatch.setattr(pipeline_module, "_generate_sql_result", _fake_generation)

    result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)

    assert result == GOOD_RESULT
    assert calls == [(SIMPLE_SCHEMA, SIMPLE_QUESTION)]
    assert len(fake.get_keys) == 1
    assert len(fake.set_calls) == 1
    key, payload, ttl = fake.set_calls[0]
    assert key == fake.get_keys[0]
    assert ttl == 42
    assert json.loads(payload) == GOOD_RESULT


def test_expired_cache_entry_is_a_miss_and_refreshes_cache(monkeypatch) -> None:
    class ExpiringRedis(FakeRedis):
        def __init__(self) -> None:
            super().__init__()
            self.expiry: dict[str, float] = {}
            self.now = 1000.0

        def get(self, key: str) -> Any:
            self.get_keys.append(key)
            if self.expiry.get(key, float("inf")) <= self.now:
                self.store.pop(key, None)
                return None
            return self.store.get(key)

        def set(self, key: str, value: str, *, ex: int | None = None) -> None:
            self.set_calls.append((key, value, ex))
            self.store[key] = value
            self.expiry[key] = self.now + (ex or 0)

    fake = ExpiringRedis()
    _install_cache(monkeypatch, fake, ttl=30)
    calls: list[tuple[str, str]] = []

    def _fake_generation(schema_context: str, question: str) -> SQLGenerationResult:
        calls.append((schema_context, question))
        return GOOD_MODEL_RESULT

    monkeypatch.setattr(pipeline_module, "_generate_sql_result", _fake_generation)

    first = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)
    assert first == GOOD_RESULT
    assert len(calls) == 1
    assert len(fake.set_calls) == 1

    fake.now += 31
    second = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)

    assert second == GOOD_RESULT
    assert len(calls) == 2
    assert len(fake.get_keys) == 2
    assert len(fake.set_calls) == 2
    assert fake.set_calls[1][2] == 30


def test_invalid_cached_payload_becomes_miss_and_is_overwritten(monkeypatch) -> None:
    fake = FakeRedis()
    key = cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, cache_module.get_model_identifier())
    fake.store[key] = "{malformed json"
    _install_cache(monkeypatch, fake)
    monkeypatch.setattr(pipeline_module, "_generate_sql_result", lambda *_a, **_k: GOOD_MODEL_RESULT)

    result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)

    assert result == GOOD_RESULT
    assert len(fake.set_calls) == 1
    assert json.loads(fake.store[key]) == GOOD_RESULT


def test_outdated_cached_payload_is_revalidated_against_current_schema(monkeypatch) -> None:
    fake = FakeRedis()
    key = cache_module.build_cache_key(SIMPLE_SCHEMA, SIMPLE_QUESTION, cache_module.get_model_identifier())
    fake.store[key] = json.dumps({
        **GOOD_RESULT,
        "sql_query": "SELECT name FROM users WHERE age > 25 AND city IN (SELECT token FROM secrets);",
        "tables_used": ["users", "secrets"],
    })
    _install_cache(monkeypatch, fake)
    monkeypatch.setattr(pipeline_module, "_generate_sql_result", lambda *_a, **_k: GOOD_MODEL_RESULT)

    result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)

    assert result == GOOD_RESULT
    assert len(fake.set_calls) == 1
    assert json.loads(fake.store[key]) == GOOD_RESULT


def test_redis_unavailable_falls_back_without_leaking_credentials(monkeypatch, caplog) -> None:
    fake = FakeRedis(fail_get=True, fail_set=True)
    _install_cache(monkeypatch, fake)
    monkeypatch.setattr(pipeline_module, "_generate_sql_result", lambda *_a, **_k: GOOD_MODEL_RESULT)

    with caplog.at_level(logging.WARNING):
        result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)

    assert result == GOOD_RESULT
    assert PASSWORD_SENTINEL not in caplog.text
    assert "redis://" not in caplog.text


def test_redis_connection_failure_disables_cache_without_interruption(monkeypatch, caplog) -> None:
    settings = cache_module.CacheSettings(enabled=True, url="redis://localhost:6379/0", ttl_seconds=60)
    with caplog.at_level(logging.WARNING):
        cache = cache_module.RedisCache(
            settings,
            backend_factory=lambda **_kwargs: FakeRedis(fail_connect=True),
        )
    assert cache.available is False
    assert PASSWORD_SENTINEL not in caplog.text
    assert "redis://" not in caplog.text


def test_redis_package_missing_disables_cache(monkeypatch) -> None:
    real_import = builtins.__import__

    def _fake_import(name: str, *args, **kwargs):
        if name == "redis" or name.startswith("redis."):
            raise ModuleNotFoundError("No module named 'redis'")
        return real_import(name, *args, **kwargs)

    settings = cache_module.CacheSettings(enabled=True, url="redis://localhost:6379/0", ttl_seconds=60)
    monkeypatch.setattr(builtins, "__import__", _fake_import)
    cache = cache_module.RedisCache(settings)
    assert cache.available is False
    assert cache.get("any-key") is None
    assert cache.set("any-key", "{}") is False


def test_cache_disabled_does_not_use_redis(monkeypatch) -> None:
    def _unexpected_factory(*_args, **_kwargs):
        raise AssertionError("Redis backend must not be created when disabled")

    monkeypatch.setattr(cache_module, "RedisCache", _unexpected_factory)
    monkeypatch.setattr(pipeline_module, "_generate_sql_result", lambda *_a, **_k: GOOD_MODEL_RESULT)

    result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)

    assert result == GOOD_RESULT
    assert isinstance(cache_module.get_cache(), cache_module.NoOpCache)


def test_unsafe_results_are_not_cached(monkeypatch) -> None:
    fake = FakeRedis()
    _install_cache(monkeypatch, fake)
    monkeypatch.setattr(
        pipeline_module,
        "_generate_sql_result",
        lambda *_a, **_k: safe_refusal("Cannot generate SQL because the request is ambiguous."),
    )

    result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)

    assert result["sql_query"] == ""
    assert set(result) == REQUIRED_FIELDS
    assert fake.set_calls == []


def test_ungrounded_generation_is_not_cached(monkeypatch) -> None:
    from text_to_sql_generator.evaluation import MockLLMFactory

    fake = FakeRedis()
    _install_cache(monkeypatch, fake)
    ungrounded = {
        **GOOD_RESULT,
        "sql_query": "SELECT email FROM users;",
    }
    with MockLLMFactory(ungrounded):
        result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)

    assert result["sql_query"] == ""
    assert set(result) == REQUIRED_FIELDS
    assert fake.set_calls == []


def test_generation_error_is_not_cached(monkeypatch) -> None:
    from text_to_sql_generator.generator import GenerationError

    fake = FakeRedis()
    _install_cache(monkeypatch, fake)

    def _failing_generation(*_args, **_kwargs):
        raise GenerationError("provider unavailable")

    monkeypatch.setattr(pipeline_module, "_generate_sql_result", _failing_generation)

    result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)

    assert result["sql_query"] == ""
    assert fake.set_calls == []


def test_cache_status_is_safe_metadata_only(monkeypatch) -> None:
    fake = FakeRedis()
    _install_cache(monkeypatch, fake)
    monkeypatch.setattr(pipeline_module, "_generate_sql_result", lambda *_a, **_k: GOOD_MODEL_RESULT)
    tracer = RecordingTracer()
    monkeypatch.setattr(observability, "get_tracer", lambda: tracer)

    miss_result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)
    assert "cache_status" not in miss_result
    root = next(span for span in tracer.spans if span.name == "text_to_sql.generate_sql")
    assert root.metadata["cache_status"] == "miss"

    hit_result = generate_sql(SIMPLE_SCHEMA, SIMPLE_QUESTION)
    assert "cache_status" not in hit_result
    root = [span for span in tracer.spans if span.name == "text_to_sql.generate_sql"][-1]
    assert root.metadata["cache_status"] == "hit"
