"""Public pipeline for Text-to-SQL generation."""

from __future__ import annotations

import logging
import os

from text_to_sql_generator.config import ConfigError
from text_to_sql_generator.generator import GenerationError
from text_to_sql_generator.generator import generate_sql as _generate_sql_result
from text_to_sql_generator.validator import safe_refusal

logger = logging.getLogger(__name__)


def _sanitize_error(exc: Exception) -> str:
    """Return an error string with potential secrets redacted."""
    message = f"{type(exc).__name__}: {exc}"
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if key:
        message = message.replace(key, "[REDACTED]")
    cause = exc.__cause__
    if cause is not None:
        cause_message = f"{type(cause).__name__}: {cause}"
        if key:
            cause_message = cause_message.replace(key, "[REDACTED]")
        message = f"{message} | cause: {cause_message}"
    return message


def generate_sql(schema_context: str, question: str) -> dict[str, object]:
    """Generate a schema-grounded SQL response as a JSON-compatible dictionary.

    Args:
        schema_context: Database schema/context supplied by the caller.
        question: Natural-language question to translate into SQL.

    Returns:
        A dictionary containing exactly four fields: ``sql_query``,
        ``explanation``, ``tables_used``, and ``conditions_applied``.
    """
    try:
        result = _generate_sql_result(schema_context, question)
        return result.model_dump()
    except (GenerationError, ConfigError) as exc:
        logger.error("SQL generation failed: %s", _sanitize_error(exc))
        return safe_refusal(
            "Cannot generate SQL because the SQL generation service is unavailable or misconfigured."
        ).model_dump()
    except Exception as exc:
        logger.error("Unexpected SQL generation failure: %s", _sanitize_error(exc))
        return safe_refusal(
            "Cannot generate SQL because an unexpected error occurred."
        ).model_dump()
