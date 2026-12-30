"""Unit tests for configuration loading (no real credentials or API calls)."""

from __future__ import annotations

import pytest

from text_to_sql_generator.config import DEFAULT_GEMINI_MODEL, ConfigError, load_settings


@pytest.fixture
def isolated_dotenv_path(monkeypatch, tmp_path):
    """Isolate environment variables and point dotenv to a nonexistent file."""
    for name in ("GOOGLE_API_KEY", "GEMINI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return str(tmp_path / "nonexistent.env")


def test_missing_google_api_key(isolated_dotenv_path: str) -> None:
    with pytest.raises(ConfigError) as exc_info:
        load_settings(dotenv_path=isolated_dotenv_path)
    assert "GOOGLE_API_KEY" in str(exc_info.value)


def test_empty_google_api_key(isolated_dotenv_path: str, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "   ")
    with pytest.raises(ConfigError) as exc_info:
        load_settings(dotenv_path=isolated_dotenv_path)
    assert "GOOGLE_API_KEY" in str(exc_info.value)


def test_default_gemini_model(isolated_dotenv_path: str, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-test-key")
    settings = load_settings(dotenv_path=isolated_dotenv_path)
    assert settings.gemini_model == DEFAULT_GEMINI_MODEL
    assert settings.google_api_key == "dummy-test-key"


def test_blank_gemini_model_uses_default(isolated_dotenv_path: str, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-test-key")
    monkeypatch.setenv("GEMINI_MODEL", "   ")
    settings = load_settings(dotenv_path=isolated_dotenv_path)
    assert settings.gemini_model == DEFAULT_GEMINI_MODEL


def test_custom_gemini_model(isolated_dotenv_path: str, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-model")
    settings = load_settings(dotenv_path=isolated_dotenv_path)
    assert settings.gemini_model == "gemini-custom-model"


def test_environment_takes_priority_over_dotenv(isolated_dotenv_path: str, monkeypatch, tmp_path) -> None:
    env_file = tmp_path / "settings.env"
    env_file.write_text(
        "GOOGLE_API_KEY=dotenv-only-key\nGEMINI_MODEL=dotenv-only-model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GOOGLE_API_KEY", "env-priority-key")
    monkeypatch.setenv("GEMINI_MODEL", "env-priority-model")

    settings = load_settings(dotenv_path=str(env_file))

    assert settings.google_api_key == "env-priority-key"
    assert settings.gemini_model == "env-priority-model"


def test_dotenv_used_when_environment_missing(isolated_dotenv_path: str, tmp_path) -> None:
    env_file = tmp_path / "settings.env"
    env_file.write_text(
        "GOOGLE_API_KEY=dotenv-key\nGEMINI_MODEL=dotenv-model\n",
        encoding="utf-8",
    )

    settings = load_settings(dotenv_path=str(env_file))

    assert settings.google_api_key == "dotenv-key"
    assert settings.gemini_model == "dotenv-model"
