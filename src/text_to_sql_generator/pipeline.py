"""Public pipeline for Text-to-SQL generation."""

from __future__ import annotations

import logging
from typing import Any

from text_to_sql_generator import cache as cache_module
from text_to_sql_generator import observability
from text_to_sql_generator.config import ConfigError
from text_to_sql_generator.generator import GenerationError
from text_to_sql_generator.generator import generate_sql as _generate_sql_result
from text_to_sql_generator.validator import safe_refusal, validate_request, validate_result

logger = logging.getLogger(__name__)

REQUIRED_FIELDS: tuple[str, ...] = (
    "sql_query",
    "explanation",
    "tables_used",
    "conditions_applied",
)


def _sanitize_error(exc: Exception) -> str:
    """Return an error string with potential secrets redacted."""
    message = f"{type(exc).__name__}: {exc}"
    cause = exc.__cause__
    if cause is not None:
        message = f"{message} | cause: {type(cause).__name__}: {cause}"
    return observability.redact_secrets(message)


def _normalize_response(result: object) -> dict[str, object]:
    """Enforce the exact four-field output contract without exposing errors."""
    if not isinstance(result, dict):
        return safe_refusal("Cannot generate SQL because an unexpected error occurred.").model_dump()
    normalized: dict[str, object] = {}
    for field in REQUIRED_FIELDS:
        value = result.get(field)
        if field in {"tables_used", "conditions_applied"}:
            normalized[field] = list(value) if isinstance(value, list) else []
        else:
            normalized[field] = value if isinstance(value, str) else ""
    return normalized


def _enforce_read_only(response: object, schema_context: str) -> dict[str, object]:
    """Deterministically revalidate any outgoing response before returning it."""
    try:
        validated = validate_result(_normalize_response(response), schema_context)
        return _normalize_response(validated.model_dump())
    except Exception:
        logger.error("Final read-only validation failed.")
        return safe_refusal(
            "Cannot generate SQL because an unexpected validation error occurred."
        ).model_dump()


def generate_sql(schema_context: str, question: str) -> dict[str, object]:
    """Generate a schema-grounded SQL response as a JSON-compatible dictionary.

    Args:
        schema_context: Database schema/context supplied by the caller.
        question: Natural-language question to translate into SQL.

    Returns:
        A dictionary containing exactly four fields: ``sql_query``,
        ``explanation``, ``tables_used``, and ``conditions_applied``.
    """
    tracer = observability.get_tracer()
    with observability.tracing_scope(tracer):
        with observability.span(
            "text_to_sql.generate_sql",
            metadata={
                "operation": "generate_sql",
                "trace_version": observability.TRACE_VERSION,
                "schema_length": len(schema_context or ""),
                "question_length": len(question or ""),
            },
        ) as root:
            active_cache: Any = None
            cache_key: str | None = None
            cache_status = "disabled"
            result: Any = None
            response: dict[str, object] | None = None
            try:
                with observability.span(
                    "input_validation",
                    metadata={"stage": "input_validation"},
                ) as validation:
                    errors = validate_request(schema_context, question)
                    validation.metadata["status"] = "error" if errors else "ok"

                if not errors:
                    active_cache = cache_module.get_cache()
                    if active_cache.available:
                        cache_status = "miss"
                        try:
                            cache_key = cache_module.build_cache_key(schema_context, question)
                            with observability.span(
                                "cache_lookup",
                                metadata={"stage": "cache_lookup"},
                            ) as lookup:
                                cached = cache_module.validate_cached_payload(
                                    active_cache.get(cache_key), schema_context
                                )
                                if cached is not None:
                                    cache_status = "hit"
                                    lookup.metadata["status"] = "hit"
                                    root.metadata.update({
                                        "status": "ok",
                                        "cache_status": cache_status,
                                        "result_type": "sql_generation_result",
                                    })
                                    response = cached
                                else:
                                    lookup.metadata["status"] = "miss"
                        except Exception:
                            logger.warning("Redis cache lookup failed; falling back to uncached generation.")
                            cache_status = "error"

                if response is None:
                    result = _generate_sql_result(schema_context, question)
            except (GenerationError, ConfigError) as exc:
                logger.error("SQL generation failed: %s", _sanitize_error(exc))
                root.metadata.update({
                    "status": "error", "error_type": type(exc).__name__, "cache_status": cache_status,
                })
                response = safe_refusal(
                    "Cannot generate SQL because the SQL generation service is unavailable or misconfigured."
                ).model_dump()
            except Exception as exc:
                logger.error("Unexpected SQL generation failure: %s", _sanitize_error(exc))
                root.metadata.update({
                    "status": "error", "error_type": type(exc).__name__, "cache_status": cache_status,
                })
                response = safe_refusal(
                    "Cannot generate SQL because an unexpected error occurred."
                ).model_dump()
            else:
                if response is None:
                    with observability.span(
                        "post_validation",
                        metadata={"stage": "post_validation"},
                    ) as post:
                        response = _normalize_response(result.model_dump() if hasattr(result, "model_dump") else result)
                        sql_generated = bool(response["sql_query"])
                        post.metadata.update({
                            "status": "ok",
                            "sql_generated": sql_generated,
                            "refused": not sql_generated,
                            "tables_count": len(response["tables_used"]),
                            "conditions_count": len(response["conditions_applied"]),
                        })
                    if cache_key is not None and active_cache is not None and sql_generated:
                        try:
                            with observability.span(
                                "cache_write",
                                metadata={"stage": "cache_write"},
                            ) as write:
                                serialized = cache_module.serialize_payload(response, schema_context)
                                written = (
                                    serialized is not None
                                    and active_cache.set(cache_key, serialized)
                                )
                                write.metadata["status"] = "ok" if written else "error"
                        except Exception:
                            logger.warning("Redis cache write failed; falling back to uncached generation.")
                    root.metadata.update({
                        "sql_generated": sql_generated,
                        "refused": not sql_generated,
                        "tables_count": len(response["tables_used"]),
                        "conditions_count": len(response["conditions_applied"]),
                    })
                root.metadata.update({
                    "status": "ok",
                    "cache_status": cache_status,
                    "result_type": "sql_generation_result",
                })
            finally:
                with observability.span(
                    "final_safety_validation",
                    metadata={"stage": "final_safety_validation"},
                ) as safety:
                    response = _enforce_read_only(response, schema_context)
                    safety.metadata.update({
                        "status": "ok",
                        "sql_generated": bool(response["sql_query"]),
                        "refused": not bool(response["sql_query"]),
                        "tables_count": len(response["tables_used"]),
                        "conditions_count": len(response["conditions_applied"]),
                    })
                root.metadata.update({
                    "sql_generated": bool(response["sql_query"]),
                    "refused": not bool(response["sql_query"]),
                    "tables_count": len(response["tables_used"]),
                    "conditions_count": len(response["conditions_applied"]),
                })
                try:
                    tracer.flush()
                except Exception as exc:
                    logger.warning("Tracing flush failed: %s", observability.redact_secrets(str(exc)))
            return response
