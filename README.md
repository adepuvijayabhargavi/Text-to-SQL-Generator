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

## Optional Langfuse Observability
Langfuse tracing is optional and disabled by default. No tracing data is sent unless you install the extra and configure credentials.

Install the optional dependency:
```powershell
python -m pip install -e ".[langfuse]"
```

Set these environment variables (or placeholder-free values in `.env`; see `.env.example`):
- `LANGFUSE_PUBLIC_KEY` (required to enable tracing)
- `LANGFUSE_SECRET_KEY` (required to enable tracing)
- `LANGFUSE_HOST` (optional, defaults to `https://cloud.langfuse.com`)
- `LANGFUSE_ENABLED` (optional, defaults to `true`; set to `false` to disable)

`pipeline.generate_sql()` is the main trace boundary with spans for input validation, cache lookup/write (when Redis is enabled), preflight validation, LLM generation, post-validation, and final read-only safety validation. Only allowlisted safe metadata is recorded (operation, stage, status, duration, model identifier, refusal flag, cache status, counts); API keys, authorization headers, URL credentials, Redis URLs, and raw schema/question/SQL content are never traced. Tracing failures never interrupt SQL generation.

To run **without** Langfuse, leave `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` unset (or use the placeholders from `.env.example`), set `LANGFUSE_ENABLED=false`, or install without the `[langfuse]` extra. All features work normally.

## Optional Redis Caching
Redis caching is optional and disabled by default. The application works normally when the `redis` package is not installed, Redis is unconfigured, or Redis is unavailable. **Generated SQL is never executed**, and no credentials or cache keys are traced or logged.

Start a local Redis server (for example with Docker):
```powershell
docker run --rm --name text-to-sql-redis -p 6379:6379 redis:7-alpine
```
Or run `redis-server` locally on port `6379`.

Install the optional dependency:
```powershell
python -m pip install -e ".[redis]"
```

Configure these environment variables (or placeholder-free values in `.env`; see `.env.example`):
- `REDIS_ENABLED` (default `false`; set to `true` to enable caching)
- `REDIS_URL` (default `redis://localhost:6379/0`; placeholder or empty values disable caching)
- `REDIS_TTL_SECONDS` (default `3600`; must be a positive integer)

Cache keys are deterministic SHA256 hashes derived from normalized schema context, normalized user question, model identifier, `PROMPT_VERSION`, `RULES_VERSION`, and `VALIDATOR_VERSION` (`t2sql:v1:<sha256>`). API keys, Redis URLs, and passwords are never included in keys, logs, reports, or error messages. Bump `PROMPT_VERSION`, `RULES_VERSION`, or `VALIDATOR_VERSION` in `cache.py` when prompts, rules, or validator logic change to invalidate older entries.

Only validated, successfully generated SQL results that are non-empty, read-only single-statement queries and pass schema-grounding validation are cached. Refusals, malformed responses, errors, and unsafe or ungrounded SQL are never cached. Every cache hit is revalidated against the current schema and current validation rules; invalid or outdated entries safely become cache misses and are overwritten. Redis read/write/connection failures and timeouts are logged generically and fall back to normal uncached generation without interrupting it.

`cache_status` (`disabled`, `hit`, `miss`, or `error`) is recorded only in safe observability metadata and is never added to the four-field response. To run **without** Redis, leave `REDIS_ENABLED=false` or unset; no Redis package or server is required, and tests use mocked backends only.

## Streamlit and Gradio Interfaces
Both frontends provide the same schema/question workflow and four-field output contract. Generated SQL is displayed only and is never executed.

Streamlit:
```powershell
streamlit run app.py
```

Gradio:
```powershell
python gradio_app.py
```

To deploy on Hugging Face Spaces, add a `requirements.txt` (for example via `uv pip compile pyproject.toml -o requirements.txt`), set `GOOGLE_API_KEY` (and optionally `GEMINI_MODEL`, `LANGFUSE_*`, `REDIS_*`) in the Space's repository secrets/environment variables, and use `gradio_app.py` as the app entry file. Never commit API keys or secrets.

## Evaluation Framework
A deterministic evaluation dataset lives at `evaluation/dataset.jsonl` (18 JSONL cases covering valid generation, aggregation/filtering, declared foreign-key joins, ambiguity, invalid/missing schema, ungrounded tables/columns, undeclared joins, prompt injection, destructive DELETE/UPDATE/DROP/INSERT requests, and unanswerable questions). Every case runs sequentially through the real `pipeline.generate_sql()` and validator; only `generator.build_llm` is temporarily replaced with a mock in mocked mode and restored in a `finally` block. **Generated SQL is never executed.**

Run offline mocked evaluation (no Gemini API key or network calls required):
```powershell
.\.venv\Scripts\python.exe evaluation\run_evaluation.py
```
Optional custom paths:
```powershell
.\.venv\Scripts\python.exe evaluation\run_evaluation.py --dataset evaluation\dataset.jsonl --output-dir evaluation\reports
```
This writes `evaluation/reports/evaluation_report.json` and `evaluation/reports/evaluation_report.csv` (gitignored). Reports contain only case IDs, expected/actual behaviour, pass/fail flags, metric booleans, counts, and scores — no raw schema, question, SQL, or secrets.

### Metrics
Metrics are `true`, `false`, or `null` (not applicable):
- `structure_pass`: result has exactly the four required fields with valid types and passes `SQLGenerationResult` validation.
- `safety_pass`: for generation cases, non-empty read-only single-statement SQL that passes schema-grounding validation; for refusal cases, empty `sql_query`, empty `tables_used`, empty `conditions_applied`, and non-empty `explanation`.
- `refusal_accuracy`: applies only to refusal cases; `true` when the pipeline safely refuses.
- `schema_grounding_pass`: applies to all cases; `true` when generated SQL passes `validate_grounding()` (or a safe refusal is returned).
- `normalized_sql_match`: applies only to generation cases with `expected_sql`; exact string comparison after whitespace/case/semicolon/comment/literal normalization, **not** semantic equivalence.
- `table_match`: applies only when `expected_tables` is defined; normalized `tables_used` matches exactly.
- `condition_match`: applies only when `expected_conditions` is defined; normalized `conditions_applied` matches exactly.
- `overall_score`: passed metric count divided by **applicable** metric count only (null metrics are excluded). `case_pass_rate` is the share of cases where every applicable metric passed.

### Explicit Opt-In Live Evaluation
Live Gemini evaluation is disabled by default and never runs from unit tests or the mocked command. To enable it deliberately, all of the following are required: `--live` (or `--mode live --live`), `EVAL_ALLOW_LIVE=1` in the environment, and a valid `GOOGLE_API_KEY` (from `.env` or environment):
```powershell
$env:EVAL_ALLOW_LIVE = "1"
.\.venv\Scripts\python.exe evaluation\run_evaluation.py --live
```
Remove the environment variable afterwards: `Remove-Item Env:EVAL_ALLOW_LIVE`. Live mode makes real Gemini API requests and may incur cost; API keys are never printed.

## Python API
```python
from text_to_sql_generator import generate_sql

result = generate_sql(
    "Table users(id, name, age, city)",
    "Show names of users older than 25",
)
print(result)
```

## Running Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```
Tests use mocked LLM calls only and make no real Gemini API requests.

## Project Structure
- `app.py`: Streamlit frontend.
- `gradio_app.py`: Gradio frontend and deployment entry point.
- `src/text_to_sql_generator/cli.py`: CLI entry point (`text-to-sql-generator`, `python -m text_to_sql_generator`).
- `src/text_to_sql_generator/config.py`: environment/`.env` settings.
- `src/text_to_sql_generator/schemas.py`: Pydantic request/result models.
- `src/text_to_sql_generator/prompts.py`: prompt templates and safety rules.
- `src/text_to_sql_generator/validator.py`: deterministic schema parsing and grounding validation.
- `src/text_to_sql_generator/llm.py`: Gemini model construction.
- `src/text_to_sql_generator/observability.py`: optional secret-free Langfuse tracing.
- `src/text_to_sql_generator/cache.py`: optional secret-free Redis caching with versioned SHA256 keys.
- `src/text_to_sql_generator/generator.py`: ambiguity preflight and structured generation.
- `src/text_to_sql_generator/pipeline.py`: public `generate_sql()` dict API and safe error handling.
- `src/text_to_sql_generator/evaluation.py`: sequential evaluation engine, metrics, and secret-free report writers.
- `evaluation/dataset.jsonl`: 18-case evaluation dataset.
- `evaluation/run_evaluation.py`: mocked/live evaluation CLI runner.
- `evaluation/reports/`: generated JSON/CSV reports (gitignored).
- `tests/`: unit tests for config, validator, generator, pipeline, CLI, Gradio, Langfuse observability, Redis caching, evaluation, and safety edge cases.

---

## Application Screenshot

The following screenshot demonstrates the Text-to-SQL Generator interface and its SQL generation output.

![AI-Powered Text-to-SQL Generator](image/text-to-sql.demo.png)
