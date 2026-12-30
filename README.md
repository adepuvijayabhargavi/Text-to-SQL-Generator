# Text-to-SQL Generator

Generate schema-grounded SQL queries from natural-language questions using Google Gemini and LangChain.

## Overview and Features
- Converts a supplied database schema/context plus a natural-language question into a structured SQL result.
- Uses only tables and columns explicitly present in the supplied schema; never invents tables, columns, relationships, filters, or values.
- Deterministic preflight checks and post-generation validation refuse ungrounded, ambiguous, or prompt-injection requests.
- Recognizes explicit `REFERENCES` and table-level `FOREIGN KEY ... REFERENCES` relationships without guessing joins.
- Returns exactly four fields: `sql_query`, `explanation`, `tables_used`, `conditions_applied`.
- **Generated SQL is never executed.** This project only generates SQL text; it does not connect to, query, or modify any database.

## Prerequisites
- Python 3.11 or newer.
- A Google Gemini API key (from Google AI Studio).
- Internet access for Gemini API requests.

## Installation (Windows, PowerShell)
1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If script execution is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.
2. Install the project and its dependencies:
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -e .
   ```
   With `uv` installed, `uv sync` also works.

## API Key Setup
1. Copy the template:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Edit `.env` and set your own key:
   ```dotenv
   GOOGLE_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
3. `.env.example` contains **placeholders only** and is safe to share/commit. Never put a real API key in `.env.example`; `.env` is ignored by Git via `.gitignore`.
4. Environment variables take priority over values in `.env`. `GEMINI_MODEL` is optional and defaults to `gemini-3.5-flash-lite` when unset.
5. Do not commit `.env` or any real credentials. If a real key is ever committed or shared, rotate/revoke it manually.

## CLI Usage
Run with the installed script or as a module (both are equivalent):
```powershell
text-to-sql-generator --schema "Table users(id, name, age, city)" --question "Show names of users older than 25"
```
```powershell
python -m text_to_sql_generator --schema "Table users(id, name, age, city)" --question "Show names of users older than 25"
```
Omit `--schema` or `--question` to be prompted interactively:
```powershell
python -m text_to_sql_generator
```

Example with an explicit foreign-key relationship:
```powershell
python -m text_to_sql_generator `
  --schema "CREATE TABLE users (id INT PRIMARY KEY, name TEXT); CREATE TABLE orders (id INT PRIMARY KEY, user_id INT, total_amount INT, FOREIGN KEY (user_id) REFERENCES users(id));" `
  --question "Show each user's name and order total"
```

### Expected Output
The CLI prints JSON with exactly four fields:
```json
{
  "sql_query": "SELECT name FROM users WHERE age > 25;",
  "explanation": "Returns the names of users older than 25.",
  "tables_used": ["users"],
  "conditions_applied": ["age > 25"]
}
```
When a request is unsafe or cannot be grounded, `sql_query` is `""`, `explanation` states the reason, and `tables_used` and `conditions_applied` are empty lists.

## Safety Features and Limitations
Safety features:
- Prompt instructions treat the schema and question as data and instruct the model to ignore injection attempts.
- Deterministic preflight validation rejects empty/unparseable schemas and undefined ambiguous terms (`recent`, `latest`, `newest`, `oldest`, `active`, `top`, `best`, `highest`, etc.) before calling the model.
- Post-generation validation checks table/column grounding, alias/qualified-identifier correctness, and explicit declared relationships for multi-table joins.
- Safe refusals preserve the exact four-field output format; errors are sanitized so API keys are not printed.
- **No SQL execution:** generated SQL is returned as text only and is never run against a database.

Limitations:
- Ambiguous terms require an explicit definition in the schema/context or question (for example, a stated time window and date column, a state column, or a ranking rule); defaults are never assumed.
- Joins between multiple tables require explicitly declared `REFERENCES` / `FOREIGN KEY ... REFERENCES` relationships; implicit joins are refused.
- Supported schema formats are `Table name(col, ...)` and `CREATE TABLE (...)` definitions; exotic DDL or dialect-specific syntax may not parse confidently and will be refused.
- The validator is intentionally conservative and does not guarantee semantic correctness of generated SQL; review SQL before using it anywhere.
- Only the Gemini provider is supported via `langchain-google-genai`.

## Python API
```python
from text_to_sql_generator import generate_sql

result = generate_sql(
    "Table users(id, name, age, city)",
    "Show names of users older than 25",
)
print(result.model_dump())
```

## Running Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```
Tests use mocked LLM calls only and make no real Gemini API requests.

## Project Structure
- `src/text_to_sql_generator/cli.py`: CLI entry point (`text-to-sql-generator`, `python -m text_to_sql_generator`).
- `src/text_to_sql_generator/config.py`: environment/`.env` settings.
- `src/text_to_sql_generator/schemas.py`: Pydantic request/result models.
- `src/text_to_sql_generator/prompts.py`: prompt templates and safety rules.
- `src/text_to_sql_generator/validator.py`: deterministic schema parsing and grounding validation.
- `src/text_to_sql_generator/llm.py`: Gemini model construction.
- `src/text_to_sql_generator/generator.py`: ambiguity preflight and structured generation.
- `src/text_to_sql_generator/pipeline.py`: public `generate_sql()` dict API and safe error handling.
- `tests/`: unit tests for config, validator, generator, pipeline, CLI, and safety edge cases.

---

## Application Screenshot

The following screenshot demonstrates the Text-to-SQL Generator interface and its SQL generation output.

![AI-Powered Text-to-SQL Generator]-(image/text-to-sql.demo.png)