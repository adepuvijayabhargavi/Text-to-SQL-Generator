"""Pydantic schemas for Text-to-SQL Generator inputs and outputs."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GenerationRequest(BaseModel):
    """Validated input for a text-to-SQL generation request."""

    model_config = ConfigDict(str_strip_whitespace=True)

    schema_context: str = Field(
        ...,
        description="Database schema/context the generated SQL must be grounded in.",
    )
    question: str = Field(
        ...,
        description="Natural-language question to translate into SQL.",
    )

    @field_validator("schema_context", "question")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        """Reject empty or whitespace-only values."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("must not be empty or whitespace-only")
        return normalized


class SQLGenerationResult(BaseModel):
    """Structured SQL generation output.

    This schema is also used for safe refusals when a request is ambiguous or
    cannot be grounded in the provided schema. In that case, ``sql_query`` is an
    empty string and the list fields are empty.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sql_query: str = Field(
        ...,
        description=(
            "Generated SQL query. May be an empty string when SQL cannot be safely generated."
        ),
    )
    explanation: str = Field(
        ...,
        description="Short explanation of the SQL query or why SQL cannot be safely generated.",
    )
    tables_used: list[str] = Field(
        ...,
        description="Table names referenced by the query. Empty for a safe refusal.",
    )
    conditions_applied: list[str] = Field(
        ...,
        description="Conditions applied by the query. Empty for a safe refusal.",
    )

    @field_validator("sql_query")
    @classmethod
    def normalize_sql_query(cls, value: str) -> str:
        """Normalize SQL query text while allowing an empty safe-refusal value."""
        return value.strip()

    @field_validator("explanation")
    @classmethod
    def validate_explanation(cls, value: str) -> str:
        """Require a non-empty explanation."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("must not be empty or whitespace-only")
        return normalized

    @field_validator("tables_used", "conditions_applied")
    @classmethod
    def validate_string_items(cls, value: list[str]) -> list[str]:
        """Ensure list items are non-empty strings."""
        normalized_items: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("list items must be non-empty strings")
            normalized = item.strip()
            if not normalized:
                raise ValueError("list items must be non-empty strings")
            normalized_items.append(normalized)
        return normalized_items
