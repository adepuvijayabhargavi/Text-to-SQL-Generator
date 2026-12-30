"""Command-line interface for the Text-to-SQL Generator."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from text_to_sql_generator.pipeline import generate_sql

REQUIRED_FIELDS = ("sql_query", "explanation", "tables_used", "conditions_applied")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        prog="text-to-sql-generator",
        description="Generate SQL from a natural-language question using a database schema context.",
    )
    parser.add_argument(
        "--schema",
        help="Database schema/context to ground SQL generation in.",
    )
    parser.add_argument(
        "--question",
        help="Natural-language question to translate into SQL.",
    )
    return parser


def _prompt_input(prompt: str) -> str:
    """Read a line of input from the user.

    Args:
        prompt: Prompt text shown to the user.

    Returns:
        The entered text, or an empty string if input is unavailable.
    """
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        return ""


def _resolve_inputs(args: argparse.Namespace) -> tuple[str, str]:
    """Resolve schema and question from CLI args or interactive prompts.

    Args:
        args: Parsed CLI arguments.

    Returns:
        A tuple of ``(schema_context, question)``.
    """
    schema_context = args.schema
    question = args.question

    interactive_needed = schema_context is None and question is None
    if interactive_needed:
        schema_context = _prompt_input("Database schema/context: ")
        question = _prompt_input("Natural-language question: ")
        return schema_context, question

    if schema_context is None:
        schema_context = _prompt_input("Database schema/context: ")
    if question is None:
        question = _prompt_input("Natural-language question: ")
    return schema_context, question


def _safe_error_result() -> dict[str, object]:
    """Return a safe four-field error result.

    Returns:
        A JSON-compatible dictionary with the required four fields.
    """
    return {
        "sql_query": "",
        "explanation": "Cannot generate SQL because an unexpected error occurred.",
        "tables_used": [],
        "conditions_applied": [],
    }


def _normalize_result(result: object) -> dict[str, object]:
    """Normalize a pipeline result to the exact four output fields.

    Args:
        result: Value returned by the pipeline.

    Returns:
        A dictionary containing only the required four fields.
    """
    if not isinstance(result, dict):
        return _safe_error_result()
    return {field: result.get(field, [] if field in {"tables_used", "conditions_applied"} else "") for field in REQUIRED_FIELDS}


def _render_json(result: dict[str, object]) -> str:
    """Render a result as readable JSON.

    Args:
        result: Result dictionary to render.

    Returns:
        Formatted JSON string.
    """
    return json.dumps(result, indent=2, ensure_ascii=False)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Text-to-SQL Generator CLI.

    Args:
        argv: Optional CLI arguments. When omitted, ``sys.argv`` is used.

    Returns:
        Process exit code.
    """
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
        schema_context, question = _resolve_inputs(args)
        result = generate_sql(schema_context, question)
        print(_render_json(_normalize_result(result)))
        return 0
    except KeyboardInterrupt:
        print(_render_json(_safe_error_result()))
        return 1
    except Exception:
        print(_render_json(_safe_error_result()))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
