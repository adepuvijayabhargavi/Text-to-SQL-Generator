"""Text-to-SQL Generator package."""

from text_to_sql_generator.cli import main
from text_to_sql_generator.pipeline import generate_sql

__all__ = ["generate_sql", "main"]
