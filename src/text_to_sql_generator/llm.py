"""Gemini model initialization for the Text-to-SQL Generator."""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI

from text_to_sql_generator.config import Settings, load_settings


def build_llm(settings: Settings | None = None) -> ChatGoogleGenerativeAI:
    """Create a configured Gemini chat model.

    Args:
        settings: Optional validated application settings. When omitted, settings
            are loaded from the environment.

    Returns:
        A configured :class:`langchain_google_genai.ChatGoogleGenerativeAI` instance.

    Raises:
        ConfigError: If required configuration is missing or invalid.
    """
    resolved_settings = settings or load_settings()
    return ChatGoogleGenerativeAI(
        model=resolved_settings.gemini_model,
        google_api_key=resolved_settings.google_api_key,
        temperature=0,
    )
