"""Configuration loading for the Text-to-SQL Generator."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True, slots=True)
class Settings:
    """Application settings loaded from environment variables.

    Attributes:
        google_api_key: API key used to authenticate with the Gemini API.
        gemini_model: Gemini model identifier to use for generation.
    """

    google_api_key: str
    gemini_model: str = DEFAULT_GEMINI_MODEL


def _required_env(name: str) -> str:
    """Return a required environment variable value.

    Args:
        name: The environment variable name.

    Returns:
        The stripped environment variable value.

    Raises:
        ConfigError: If the variable is missing or empty.
    """
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigError(
            f"Missing required environment variable: {name}. "
            f"Set it in your environment or in a .env file (see .env.example)."
        )
    return value


def load_settings(*, dotenv_path: str | None = None) -> Settings:
    """Load and validate application settings.

    Environment variables are read from the process environment. A ``.env`` file
    is loaded when present (without overriding existing environment variables).

    Args:
        dotenv_path: Optional explicit path to a ``.env`` file.

    Returns:
        A validated :class:`Settings` instance.

    Raises:
        ConfigError: If required configuration is missing or invalid.
    """
    load_dotenv(dotenv_path=dotenv_path, override=False)

    google_api_key = _required_env("GOOGLE_API_KEY")
    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

    return Settings(google_api_key=google_api_key, gemini_model=gemini_model)
