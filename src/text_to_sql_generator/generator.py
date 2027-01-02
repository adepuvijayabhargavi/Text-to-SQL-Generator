"""Core SQL generation logic."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import ValidationError

from text_to_sql_generator import observability
from text_to_sql_generator.llm import build_llm
from text_to_sql_generator.prompts import build_prompt_template
from text_to_sql_generator.schemas import GenerationRequest, SQLGenerationResult
from text_to_sql_generator.validator import (
    extract_schema_identifiers,
    safe_refusal,
    validate_request,
    validate_result,
)


class GenerationError(RuntimeError):
    """Raised when SQL generation fails due to model or parsing errors."""


_TEMPORAL_TERMS: frozenset[str] = frozenset({
    "recent", "recently", "latest", "newest", "oldest", "earliest",
})
_STATE_TERMS: frozenset[str] = frozenset({"active", "inactive"})
_RANKING_TERMS: frozenset[str] = frozenset({"top", "best", "highest", "lowest"})
_AMBIGUOUS_TERMS: tuple[str, ...] = (
    "recent", "recently", "latest", "newest", "oldest", "earliest",
    "active", "inactive",
    "top", "best", "highest", "lowest",
)

_TEMPORAL_COLUMN_HINTS: tuple[str, ...] = (
    "date", "time", "timestamp", "created", "updated", "modified", "datetime",
    "year", "month", "day",
)

_TIME_WINDOW_RE = re.compile(
    r"\b(?:last|past|previous|within)\s+\d+\s+(?:day|week|month|year)s?\b"
    r"|\bsince\s+\d{4}-\d{2}-\d{2}\b",
    re.IGNORECASE,
)
_RANKING_BASIS_RE = re.compile(r"\b(?:by|of)\s+([A-Za-z_][\w$]*)\b", re.IGNORECASE)
_MISSING_GUIDANCE: dict[str, str] = {
    "temporal": "a date/timestamp column with an explicit time window or a schema note defining {term!r}",
    "state": "a column or explicit schema note defining {term!r}",
    "ranking": "an explicit ranking column, sorting rule, or schema note defining {term!r}",
}


def _contains_term(question: str, term: str) -> bool:
    """Return whether a term appears as a whole word in a question."""
    return re.search(rf"\b{re.escape(term)}\b", question, flags=re.IGNORECASE) is not None


def _has_explicit_definition(term: str, schema_context: str) -> bool:
    """Return whether the schema context explicitly defines the term's meaning."""
    pattern = re.compile(
        r"(?:^|[\n;])\s*(?:--|#|/\*)?\s*[\"']?" + re.escape(term) + r"[\"']?\s*"
        r"(?:means|:|=|is defined as|refers to)\s*\S+",
        re.IGNORECASE | re.MULTILINE,
    )
    return pattern.search(schema_context) is not None


def _term_group(term: str) -> str:
    if term in _TEMPORAL_TERMS:
        return "temporal"
    if term in _STATE_TERMS:
        return "state"
    return "ranking"


def _term_is_defined(
    term: str,
    schema_context: str,
    question: str,
    all_columns: set[str],
) -> bool:
    """Return whether a term's meaning is explicitly supplied, never assumed."""
    if _has_explicit_definition(term, schema_context):
        return True

    group = _term_group(term)
    if group == "state":
        candidates = {term, f"is_{term}", f"{term}_flag", f"{term}_status"}
        return bool(candidates & all_columns)

    if group == "temporal":
        if not _TIME_WINDOW_RE.search(question):
            return False
        known_temporal_columns = {
            column for column in all_columns
            if any(hint in column for hint in _TEMPORAL_COLUMN_HINTS)
        }
        return any(
            re.search(rf"\b{re.escape(column)}\b", question, re.IGNORECASE)
            for column in known_temporal_columns
        )

    for match in _RANKING_BASIS_RE.finditer(question):
        if match.group(1).lower() in all_columns:
            return True
    words = re.findall(r"[A-Za-z_][\w$]*", question)
    for index, word in enumerate(words[:-1]):
        if word.lower() == term and words[index + 1].lower() in all_columns:
            return True
    return False


def _detect_ambiguity(schema_context: str, question: str) -> str | None:
    """Detect ambiguous requests whose meaning is not explicitly defined.

    Args:
        schema_context: Database schema/context supplied by the caller.
        question: Natural-language question supplied by the caller.

    Returns:
        An ambiguity explanation identifying the missing information, or
        ``None`` when no undefined ambiguous term is found.
    """
    schema = extract_schema_identifiers(schema_context)
    all_columns = schema.all_normalized_columns

    for term in _AMBIGUOUS_TERMS:
        if not _contains_term(question, term):
            continue
        if _term_is_defined(term, schema_context, question, all_columns):
            continue
        missing = _MISSING_GUIDANCE[_term_group(term)].format(term=term)
        return (
            f"Cannot generate SQL because the meaning of {term!r} is not defined "
            f"in the supplied database context. Provide {missing} instead of assuming a default."
        )

    return None


def _preflight_refusal(schema_context: str, question: str) -> SQLGenerationResult | None:
    """Return a safe refusal for invalid or obviously ungrounded requests.

    Args:
        schema_context: Database schema/context supplied by the caller.
        question: Natural-language question supplied by the caller.

    Returns:
        A safe refusal result, or ``None`` when the request can proceed to the model.
    """
    request_errors = validate_request(schema_context, question)
    if request_errors:
        missing = []
        if any("schema_context" in error for error in request_errors):
            missing.append("a database schema context")
        if any("question" in error for error in request_errors):
            missing.append("a natural-language question")
        if len(missing) == 2:
            message = "Cannot generate SQL because a database schema context and a natural-language question are required."
        elif missing[0] == "a database schema context":
            message = "Cannot generate SQL because no database schema context was provided."
        else:
            message = "Cannot generate SQL because no natural-language question was provided."
        return safe_refusal(message)

    # Validate request shape using the Pydantic model (whitespace/emptiness).
    try:
        GenerationRequest(schema_context=schema_context, question=question)
    except ValidationError:
        return safe_refusal("Cannot generate SQL because the request is missing required information.")

    schema = extract_schema_identifiers(schema_context)
    if not schema.parse_confident:
        return safe_refusal(
            "Cannot generate SQL because the supplied database schema context does not contain "
            "reliably parseable table and column information."
        )

    ambiguity_reason = _detect_ambiguity(schema_context, question)
    if ambiguity_reason:
        return safe_refusal(ambiguity_reason)

    return None


def _coerce_result(response: Any) -> SQLGenerationResult:
    """Coerce a structured LLM response into a SQLGenerationResult.

    Args:
        response: Raw response returned by the structured model invocation.

    Returns:
        Parsed SQL generation result.

    Raises:
        GenerationError: If the response cannot be parsed into the expected schema.
    """
    if isinstance(response, SQLGenerationResult):
        return response
    if isinstance(response, dict):
        try:
            return SQLGenerationResult.model_validate(response)
        except ValidationError as exc:
            raise GenerationError("Model returned an invalid structured response.") from exc
    if isinstance(response, BaseException):
        raise GenerationError("Model invocation failed.") from response

    # Some LangChain structured outputs may return a pydantic-like object with model_dump.
    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump):
        try:
            return SQLGenerationResult.model_validate(model_dump())
        except Exception as exc:
            raise GenerationError("Model returned an invalid structured response.") from exc

    raise GenerationError("Model returned a malformed response.")


def generate_sql(
    schema_context: str,
    question: str,
    *,
    llm: BaseChatModel | None = None,
) -> SQLGenerationResult:
    """Generate a schema-grounded SQL query from a natural-language question.

    Args:
        schema_context: Database schema/context supplied by the caller.
        question: Natural-language question to translate into SQL.
        llm: Optional chat model instance. When omitted, a configured Gemini model
            is created from environment settings.

    Returns:
        A validated :class:`SQLGenerationResult`. Unsafe or ungrounded requests
        return a safe refusal using the same four output fields.

    Raises:
        GenerationError: If the model invocation or response parsing fails.
    """
    with observability.span(
        "preflight_validation",
        metadata={"stage": "preflight_validation"},
    ) as preflight:
        refusal = _preflight_refusal(schema_context, question)
        preflight.metadata.update({"refused": refusal is not None, "status": "ok"})
    if refusal is not None:
        return refusal

    with observability.span(
        "llm_generation",
        metadata={"stage": "llm_generation"},
    ) as generation:
        prompt = build_prompt_template()
        try:
            model = llm or build_llm()
            model_name = getattr(model, "model", None)
            if isinstance(model_name, str) and model_name:
                generation.metadata["model"] = model_name
                observability.update_metadata({"model": model_name})
            structured_model = model.with_structured_output(SQLGenerationResult)
            chain = prompt | structured_model
            response = chain.invoke({"schema_context": schema_context, "question": question})
        except GenerationError:
            raise
        except Exception as exc:
            raise GenerationError("Failed to generate SQL from the language model.") from exc

        try:
            result = _coerce_result(response)
        except GenerationError:
            raise
        except Exception as exc:
            raise GenerationError("Model returned a malformed response.") from exc

    with observability.span(
        "post_validation",
        metadata={"stage": "post_validation"},
    ) as validation:
        validated = validate_result(result, schema_context)
        validation.metadata.update({
            "refused": validated.sql_query == "",
            "sql_generated": bool(validated.sql_query),
            "status": "ok",
        })
    return validated
