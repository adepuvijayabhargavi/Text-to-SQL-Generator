"""Optional Langfuse observability with safe, secret-free trace metadata."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import re
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_LANGFUSE_HOST = "https://cloud.langfuse.com"
TRACE_VERSION = "1"

_SAFE_METADATA_KEYS: frozenset[str] = frozenset({
    "operation",
    "stage",
    "status",
    "duration_ms",
    "model",
    "result_type",
    "refused",
    "sql_generated",
    "error_type",
    "cache_status",
    "trace_version",
    "schema_length",
    "question_length",
    "tables_count",
    "conditions_count",
})
_DISABLED_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})
_PLACEHOLDER_MARKERS: tuple[str, ...] = (
    "your_", "placeholder", "changeme", "replace_me", "<",
)
_SECRET_ENV_NAMES: tuple[str, ...] = (
    "GOOGLE_API_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "REDIS_URL",
)
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9_-]{6,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE),
    re.compile(r"://[^\s/@:]+:[^\s/@]+@", re.IGNORECASE),
)
_MAX_METADATA_STRING_LENGTH = 128


@dataclass(frozen=True, slots=True)
class LangfuseSettings:
    """Langfuse connection settings loaded from environment variables."""

    public_key: str = field(repr=False)
    secret_key: str = field(repr=False)
    host: str = DEFAULT_LANGFUSE_HOST


@dataclass
class SpanContext:
    """Safe, mutable metadata for an active tracing span."""

    name: str
    metadata: dict[str, object]


def redact_secrets(text: str) -> str:
    """Redact known credentials and credential-like patterns from text."""
    redacted = text
    secret_values = [os.getenv(name, "").strip() for name in _SECRET_ENV_NAMES]
    secret_values.extend(
        value.strip()
        for name, value in os.environ.items()
        if any(token in name.upper() for token in ("KEY", "TOKEN", "SECRET", "PASSWORD", "URL"))
    )
    for value in sorted({v for v in secret_values if len(v) >= 6}, key=len, reverse=True):
        redacted = redacted.replace(value, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def sanitize_metadata(metadata: Mapping[str, object] | None) -> dict[str, object]:
    """Return an allowlisted, secret-free metadata dictionary."""
    if not metadata:
        return {}
    safe: dict[str, object] = {}
    for key, value in metadata.items():
        if key not in _SAFE_METADATA_KEYS:
            continue
        if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
            safe[key] = value
        elif isinstance(value, str):
            safe[key] = redact_secrets(value)[:_MAX_METADATA_STRING_LENGTH]
    return safe


def load_langfuse_settings(*, dotenv_path: str | None = None) -> LangfuseSettings | None:
    """Load optional Langfuse settings, returning ``None`` when not configured.

    Environment variables take priority over ``.env``. Placeholder values from
    ``.env.example`` are treated as unconfigured.
    """
    load_dotenv(dotenv_path=dotenv_path, override=False)

    if os.getenv("LANGFUSE_ENABLED", "true").strip().lower() in _DISABLED_VALUES:
        return None

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not public_key or not secret_key:
        return None
    combined = (public_key + " " + secret_key).lower()
    if any(marker in combined for marker in _PLACEHOLDER_MARKERS):
        return None

    host = os.getenv("LANGFUSE_HOST", DEFAULT_LANGFUSE_HOST).strip() or DEFAULT_LANGFUSE_HOST
    return LangfuseSettings(public_key=public_key, secret_key=secret_key, host=host)


class Tracer:
    """Minimal tracing interface used by the pipeline."""

    def span(
        self,
        name: str,
        metadata: Mapping[str, object] | None = None,
    ) -> contextlib.AbstractContextManager[SpanContext]:
        raise NotImplementedError

    def flush(self) -> None:
        return None


class NoOpTracer(Tracer):
    """Tracer used when Langfuse is disabled or unavailable."""

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        metadata: Mapping[str, object] | None = None,
    ) -> Iterator[SpanContext]:
        yield SpanContext(name=name, metadata=sanitize_metadata(metadata))


class _LangfuseSpanAdapter:
    """Wrap Langfuse span APIs across SDK versions without raising."""

    def __init__(self, client: Any, name: str, metadata: dict[str, object]) -> None:
        self._client = client
        self._name = name
        self._metadata = metadata
        self._span: Any = None
        self._cm: Any = None
        self._started = False

    def __enter__(self) -> SpanContext:
        start_time = time.perf_counter()
        try:
            if hasattr(self._client, "start_as_current_observation"):
                self._cm = self._client.start_as_current_observation(
                    name=self._name,
                    metadata=dict(self._metadata),
                )
                self._span = self._cm.__enter__()
            elif hasattr(self._client, "start_span"):
                self._span = self._client.start_span(
                    name=self._name,
                    metadata=dict(self._metadata),
                )
        except Exception as exc:
            logger.warning("Langfuse span start failed: %s", redact_secrets(str(exc)))
            self._span = None
            self._cm = None
        self._started = True
        self._start_time = start_time
        return SpanContext(name=self._name, metadata=self._metadata)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        duration_ms = round((time.perf_counter() - getattr(self, "_start_time", time.perf_counter())) * 1000, 2)
        self._metadata["duration_ms"] = duration_ms
        self._metadata["status"] = "error" if exc_type is not None else self._metadata.get("status", "ok")
        if exc_type is not None:
            self._metadata["error_type"] = exc_type.__name__
        safe_metadata = sanitize_metadata(self._metadata)
        try:
            if self._span is not None:
                update = getattr(self._span, "update", None)
                if callable(update):
                    update(metadata=safe_metadata)
                if self._cm is None:
                    end = getattr(self._span, "end", None)
                    if callable(end):
                        end()
        except Exception as span_exc:
            logger.warning("Langfuse span update failed: %s", redact_secrets(str(span_exc)))
        finally:
            if self._cm is not None:
                try:
                    self._cm.__exit__(exc_type, exc, tb)
                except Exception as cm_exc:
                    logger.warning("Langfuse span close failed: %s", redact_secrets(str(cm_exc)))
        return False


class LangfuseTracer(Tracer):
    """Tracer that sends safe spans to Langfuse when the SDK is available."""

    def __init__(
        self,
        settings: LangfuseSettings,
        *,
        client_factory: Any = None,
    ) -> None:
        self._settings = settings
        self._client: Any = None
        try:
            if client_factory is not None:
                self._client = client_factory(
                    public_key=settings.public_key,
                    secret_key=settings.secret_key,
                    host=settings.host,
                )
            else:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.public_key,
                    secret_key=settings.secret_key,
                    host=settings.host,
                )
        except Exception as exc:
            logger.warning("Langfuse initialization failed: %s", redact_secrets(str(exc)))
            self._client = None

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        metadata: Mapping[str, object] | None = None,
    ) -> Iterator[SpanContext]:
        safe_metadata = sanitize_metadata(metadata)
        with _LangfuseSpanAdapter(self._client, name, safe_metadata) as ctx:
            yield ctx

    def flush(self) -> None:
        if self._client is None:
            return
        try:
            flush = getattr(self._client, "flush", None)
            if callable(flush):
                flush()
        except Exception as exc:
            logger.warning("Langfuse flush failed: %s", redact_secrets(str(exc)))


_noop_tracer = NoOpTracer()
_tracer_cache: tuple[LangfuseSettings, LangfuseTracer] | None = None
_current_tracer: contextvars.ContextVar[Tracer] = contextvars.ContextVar(
    "text_to_sql_generator_tracer", default=_noop_tracer
)
_active_span: contextvars.ContextVar[SpanContext | None] = contextvars.ContextVar(
    "text_to_sql_generator_active_span", default=None
)
_root_span: contextvars.ContextVar[SpanContext | None] = contextvars.ContextVar(
    "text_to_sql_generator_root_span", default=None
)


def get_tracer() -> Tracer:
    """Return a configured Langfuse tracer or a no-op tracer."""
    global _tracer_cache
    try:
        settings = load_langfuse_settings()
        if settings is None:
            return _noop_tracer
        if _tracer_cache is None or _tracer_cache[0] != settings:
            _tracer_cache = (settings, LangfuseTracer(settings))
        return _tracer_cache[1]
    except Exception as exc:
        logger.warning("Langfuse observability disabled: %s", redact_secrets(str(exc)))
        return _noop_tracer


def reset_tracer() -> None:
    """Clear the cached tracer (primarily for tests)."""
    global _tracer_cache
    _tracer_cache = None


@contextlib.contextmanager
def tracing_scope(tracer: Tracer) -> Iterator[Tracer]:
    """Activate a tracer for the duration of a request."""
    token = _current_tracer.set(tracer)
    try:
        yield tracer
    finally:
        _current_tracer.reset(token)


@contextlib.contextmanager
def span(name: str, metadata: Mapping[str, object] | None = None) -> Iterator[SpanContext]:
    """Create a span using the active tracer, never raising on tracing errors."""
    safe_metadata = sanitize_metadata(metadata)
    stack = contextlib.ExitStack()
    try:
        ctx = stack.enter_context(_current_tracer.get().span(name, metadata=safe_metadata))
    except Exception as exc:
        stack.close()
        logger.warning("Tracing span failed: %s", redact_secrets(str(exc)))
        yield SpanContext(name=name, metadata=safe_metadata)
        return
    active_token = _active_span.set(ctx)
    root_token = _root_span.set(ctx if _root_span.get() is None else _root_span.get())
    try:
        with stack:
            yield ctx
    finally:
        _active_span.reset(active_token)
        _root_span.reset(root_token)


def update_metadata(metadata: Mapping[str, object]) -> None:
    """Add safe metadata to the active span and the root trace span."""
    safe = sanitize_metadata(metadata)
    active = _active_span.get()
    if active is not None:
        active.metadata.update(safe)
    root = _root_span.get()
    if root is not None and root is not active:
        root.metadata.update(safe)
