"""Optional Redis caching for validated, schema-grounded SQL results."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from dotenv import load_dotenv
from pydantic import ValidationError

from text_to_sql_generator import observability
from text_to_sql_generator.config import DEFAULT_GEMINI_MODEL
from text_to_sql_generator.schemas import SQLGenerationResult
from text_to_sql_generator.validator import is_read_only_single_statement, validate_grounding

logger = logging.getLogger(__name__)

CACHE_KEY_PREFIX = "t2sql:v1"
PROMPT_VERSION = "2"
RULES_VERSION = "2"
VALIDATOR_VERSION = "2"
DEFAULT_REDIS_URL = "redis://localhost:6379/0"
DEFAULT_TTL_SECONDS = 3600
_CONNECT_TIMEOUT_SECONDS = 2
_SOCKET_TIMEOUT_SECONDS = 2
_DISABLED_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})
_PLACEHOLDER_MARKERS: tuple[str, ...] = (
    "your_", "placeholder", "changeme", "replace_me", "<",
)
_REQUIRED_FIELDS: frozenset[str] = frozenset(SQLGenerationResult.model_fields)


@dataclass(frozen=True, slots=True)
class CacheSettings:
    """Connection settings for optional Redis caching."""

    enabled: bool = False
    url: str = field(default="", repr=False)
    ttl_seconds: int = DEFAULT_TTL_SECONDS


class CacheBackend(Protocol):
    """Minimal Redis-compatible get/set interface used by the pipeline."""

    def get(self, key: str) -> Any:
        raise NotImplementedError

    def set(self, key: str, value: str, *, ex: int) -> Any:
        raise NotImplementedError


def load_cache_settings(*, dotenv_path: str | None = None) -> CacheSettings:
    """Load optional Redis settings, returning a disabled config by default."""
    load_dotenv(dotenv_path=dotenv_path, override=False)

    if os.getenv("REDIS_ENABLED", "false").strip().lower() in _DISABLED_VALUES:
        return CacheSettings(enabled=False)

    url = os.getenv("REDIS_URL", DEFAULT_REDIS_URL).strip()
    if not url or any(marker in url.lower() for marker in _PLACEHOLDER_MARKERS):
        logger.warning("Redis cache disabled: no valid REDIS_URL configured.")
        return CacheSettings(enabled=False)

    raw_ttl = os.getenv("REDIS_TTL_SECONDS", str(DEFAULT_TTL_SECONDS)).strip()
    try:
        ttl_seconds = int(raw_ttl)
    except ValueError:
        logger.warning("Redis cache disabled: REDIS_TTL_SECONDS is not a valid integer.")
        return CacheSettings(enabled=False)
    if ttl_seconds <= 0:
        logger.warning("Redis cache disabled: REDIS_TTL_SECONDS must be positive.")
        return CacheSettings(enabled=False)

    return CacheSettings(enabled=True, url=url, ttl_seconds=ttl_seconds)


def get_model_identifier() -> str:
    """Return the configured Gemini model identifier without requiring an API key."""
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def normalize_schema_context(schema_context: str) -> str:
    """Normalize schema whitespace while preserving identifier casing."""
    return " ".join((schema_context or "").split())


def normalize_question(question: str) -> str:
    """Normalize question whitespace and casing."""
    return " ".join((question or "").lower().split())


def build_cache_key(
    schema_context: str,
    question: str,
    model_identifier: str | None = None,
    *,
    prompt_version: str | None = None,
    rules_version: str | None = None,
    validator_version: str | None = None,
) -> str:
    """Build a deterministic SHA256 key without secrets or credentials."""
    model = (model_identifier if model_identifier is not None else get_model_identifier()).strip()
    version_prompt = PROMPT_VERSION if prompt_version is None else str(prompt_version)
    version_rules = RULES_VERSION if rules_version is None else str(rules_version)
    version_validator = VALIDATOR_VERSION if validator_version is None else str(validator_version)
    canonical = json.dumps(
        [
            observability.redact_secrets(normalize_schema_context(schema_context)),
            observability.redact_secrets(normalize_question(question)),
            observability.redact_secrets(model),
            version_prompt,
            version_rules,
            version_validator,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{CACHE_KEY_PREFIX}:{digest}"


class NoOpCache:
    """Cache used when Redis is disabled or unavailable."""

    available = False

    def get(self, key: str) -> None:
        return None

    def set(self, key: str, value: str) -> bool:
        return False


class RedisCache:
    """Optional Redis cache that degrades silently on any Redis error."""

    def __init__(
        self,
        settings: CacheSettings,
        *,
        backend_factory: Any = None,
    ) -> None:
        self.settings = settings
        self.available = False
        self._backend: Any = None
        if not settings.enabled:
            return
        try:
            if backend_factory is not None:
                self._backend = backend_factory(url=settings.url)
            else:
                redis_module = importlib.import_module("redis")
                self._backend = redis_module.Redis.from_url(
                    settings.url,
                    decode_responses=True,
                    socket_connect_timeout=_CONNECT_TIMEOUT_SECONDS,
                    socket_timeout=_SOCKET_TIMEOUT_SECONDS,
                )
            self.available = True
        except ModuleNotFoundError:
            logger.warning("Redis cache disabled: Redis package is not installed.")
            self._backend = None
            self.available = False
        except Exception:
            logger.warning("Redis cache disabled: initialization failed.")
            self._backend = None
            self.available = False

    def get(self, key: str) -> Any:
        if not self.available:
            return None
        try:
            return self._backend.get(key)
        except Exception:
            logger.warning("Redis cache read failed; falling back to uncached generation.")
            return None

    def set(self, key: str, value: str) -> bool:
        if not self.available:
            return False
        try:
            self._backend.set(key, value, ex=self.settings.ttl_seconds)
            return True
        except Exception:
            logger.warning("Redis cache write failed; falling back to uncached generation.")
            return False


_cache_singleton: tuple[CacheSettings, CacheBackend] | None = None


def get_cache() -> CacheBackend:
    """Return a cached Redis backend or a no-op cache."""
    global _cache_singleton
    settings = load_cache_settings()
    if not settings.enabled:
        return NoOpCache()
    if _cache_singleton is None or _cache_singleton[0] != settings:
        _cache_singleton = (settings, RedisCache(settings))
    return _cache_singleton[1]


def reset_cache() -> None:
    """Clear the cached Redis backend (primarily for tests)."""
    global _cache_singleton
    _cache_singleton = None


def _validated_payload(payload: Any, schema_context: str) -> dict[str, Any] | None:
    """Validate a candidate or cached result against current structure and rules."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (ValueError, TypeError):
            return None
    if isinstance(payload, SQLGenerationResult):
        payload = payload.model_dump()
    if not isinstance(payload, dict) or set(payload.keys()) != _REQUIRED_FIELDS:
        return None
    try:
        parsed = SQLGenerationResult.model_validate(payload)
    except ValidationError:
        return None
    if not parsed.sql_query.strip():
        return None
    if not is_read_only_single_statement(parsed.sql_query):
        return None
    if validate_grounding(parsed, schema_context):
        return None
    return parsed.model_dump()


def validate_cached_payload(raw: Any, schema_context: str) -> dict[str, Any] | None:
    """Revalidate a Redis cache hit against the current schema and rules."""
    return _validated_payload(raw, schema_context)


def is_cacheable(result: Any, schema_context: str) -> bool:
    """Return whether a generated result may be safely cached."""
    return _validated_payload(result, schema_context) is not None


def serialize_payload(result: Any, schema_context: str) -> str | None:
    """Serialize a validated result for Redis storage."""
    validated = _validated_payload(result, schema_context)
    if validated is None:
        return None
    return json.dumps(validated, ensure_ascii=False, separators=(",", ":"))
