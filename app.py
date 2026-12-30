"""Streamlit frontend for the Text-to-SQL Generator."""

from __future__ import annotations

from typing import Any

import streamlit as st

from text_to_sql_generator.pipeline import generate_sql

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
    return {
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


def _render_result(result: dict[str, Any]) -> None:
    """Display a generated result or a clear safety-refusal message."""
    sql_query = result["sql_query"]
    explanation = result["explanation"]

    if not sql_query.strip():
        st.warning(f"Safety refusal: {explanation}")
        return

    st.subheader("Generated SQL")
    st.code(sql_query, language="sql")

    if hasattr(st, "copy_button"):
        st.copy_button(sql_query, label="Copy SQL")
    else:
        st.caption("Use the copy icon in the SQL code block above to copy the query.")

    st.subheader("Explanation")
    st.write(explanation)

    st.subheader("Tables Used")
    st.write(", ".join(str(item) for item in result["tables_used"]) or "None")

    st.subheader("Conditions Applied")
    st.write("; ".join(str(item) for item in result["conditions_applied"]) or "None")


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(page_title="AI-Powered Text-to-SQL Generator")
    st.title("AI-Powered Text-to-SQL Generator")
    st.markdown(
        "Generate schema-grounded SQL from a natural-language question. "
        "Generated SQL is displayed only and is never executed."
    )

    schema_context = st.text_area(
        "Database Schema / Context",
        height=260,
        placeholder="Table users(id, name, age, city)\nTable orders(id, user_id, total_amount)",
    )
    question = st.text_input(
        "Natural-Language Question",
        placeholder="Show names of users older than 25",
    )

    if st.button("Generate SQL", type="primary"):
        try:
            result = generate_sql(schema_context, question)
        except Exception:
            st.error(_SAFE_ERROR_MESSAGE)
            return
        _render_result(_normalize_result(result))


if __name__ == "__main__":
    main()
