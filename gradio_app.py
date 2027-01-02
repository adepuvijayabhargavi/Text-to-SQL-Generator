"""Gradio frontend for the Text-to-SQL Generator."""

from __future__ import annotations

from typing import Any

import gradio as gr

from text_to_sql_generator.pipeline import generate_sql
from text_to_sql_generator.validator import is_read_only_single_statement, safe_refusal

REQUIRED_FIELDS: tuple[str, ...] = (
    "sql_query",
    "explanation",
    "tables_used",
    "conditions_applied",
)

_SAFE_ERROR_MESSAGE = (
    "Cannot generate SQL because an unexpected error occurred. "
    "Please check your configuration and try again."
)


def _normalize_result(result: Any) -> dict[str, Any]:
    """Return exactly the four required output fields."""
    if not isinstance(result, dict):
        return {
            "sql_query": "",
            "explanation": _SAFE_ERROR_MESSAGE,
            "tables_used": [],
            "conditions_applied": [],
        }
    normalized = {
        "sql_query": result.get("sql_query", "") if isinstance(result.get("sql_query"), str) else "",
        "explanation": (
            result.get("explanation", "") if isinstance(result.get("explanation"), str) else ""
        ),
        "tables_used": (
            list(result.get("tables_used", []))
            if isinstance(result.get("tables_used"), list)
            else []
        ),
        "conditions_applied": (
            list(result.get("conditions_applied", []))
            if isinstance(result.get("conditions_applied"), list)
            else []
        ),
    }
    if normalized["sql_query"].strip() and not is_read_only_single_statement(normalized["sql_query"]):
        return safe_refusal(
            "Cannot generate SQL because only a single read-only SELECT query is allowed."
        ).model_dump()
    return normalized


def _format_list(values: list[Any]) -> str:
    if not values:
        return "None"
    return ", ".join(str(item) for item in values)


def _format_conditions(values: list[Any]) -> str:
    if not values:
        return "None"
    return "; ".join(str(item) for item in values)


def generate_sql_response(schema_context: str, question: str) -> tuple[str, str, str, str, str]:
    """Generate SQL using the existing pipeline and return UI-ready fields.

    Returns:
        (status, sql_query, explanation, tables_used, conditions_applied)
    """
    try:
        result = generate_sql(schema_context or "", question or "")
    except Exception:
        normalized = _normalize_result(None)
    else:
        normalized = _normalize_result(result)

    sql_query = normalized["sql_query"]
    explanation = normalized["explanation"]
    tables_used = _format_list(normalized["tables_used"])
    conditions_applied = _format_conditions(normalized["conditions_applied"])

    if not sql_query.strip():
        status = f"Safety refusal: {explanation}"
        return status, "", explanation, tables_used, conditions_applied

    status = "SQL generated successfully."
    return status, sql_query, explanation, tables_used, conditions_applied


def build_demo() -> gr.Blocks:
    """Build the Gradio interface."""
    with gr.Blocks(title="AI-Powered Text-to-SQL Generator") as demo:
        gr.Markdown("# AI-Powered Text-to-SQL Generator")
        gr.Markdown(
            "Generate schema-grounded SQL from a natural-language question. "
            "Generated SQL is displayed only and is never executed."
        )

        schema_context = gr.Textbox(
            label="Database Schema / Context",
            lines=10,
            placeholder="Table users(id, name, age, city)\nTable orders(id, user_id, total_amount)",
        )
        question = gr.Textbox(
            label="Natural-Language Question",
            lines=2,
            placeholder="Show names of users older than 25",
        )
        generate_button = gr.Button("Generate SQL", variant="primary")

        status = gr.Textbox(label="Status", interactive=False)
        sql_output = gr.Code(label="Generated SQL", language="sql")
        explanation_output = gr.Textbox(label="Explanation", interactive=False, lines=4)
        tables_output = gr.Textbox(label="Tables Used", interactive=False)
        conditions_output = gr.Textbox(label="Conditions Applied", interactive=False)

        generate_button.click(
            fn=generate_sql_response,
            inputs=[schema_context, question],
            outputs=[status, sql_output, explanation_output, tables_output, conditions_output],
        )

    return demo


def main() -> None:
    """Launch the Gradio application."""
    demo = build_demo()
    demo.launch()


if __name__ == "__main__":
    main()
