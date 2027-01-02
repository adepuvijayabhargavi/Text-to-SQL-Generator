"""Deterministic, schema-aware validation for Text-to-SQL outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import ValidationError

from text_to_sql_generator.schemas import SQLGenerationResult

_SQL_KEYWORDS: set[str] = {
    "select", "from", "where", "and", "or", "not", "in", "is", "null", "like",
    "between", "exists", "case", "when", "then", "else", "end", "as", "on",
    "join", "inner", "left", "right", "full", "outer", "cross", "group", "by",
    "order", "asc", "desc", "having", "limit", "offset", "distinct", "all",
    "union", "insert", "into", "values", "update", "set", "delete", "create",
    "table", "with", "recursive", "true", "false", "cast", "over", "partition",
    "rows", "range", "preceding", "following", "current", "row", "filter",
    "within", "except", "intersect", "natural", "using", "lateral", "fetch",
    "first", "next", "only", "percent", "ties", "nulls", "last", "default",
    "primary", "key", "foreign", "references", "constraint", "check", "unique",
    "index", "if", "collate",
}

_SQL_BUILTINS: set[str] = {
    "count", "sum", "avg", "min", "max", "coalesce", "nullif", "lower", "upper",
    "trim", "ltrim", "rtrim", "length", "substr", "substring", "replace", "concat",
    "round", "floor", "ceil", "ceiling", "abs", "mod", "power", "sqrt",
    "now", "current_date", "current_time", "current_timestamp", "date", "time",
    "datetime", "timestamp", "year", "month", "day", "hour", "minute", "second",
    "extract", "strftime", "date_part", "age", "to_char", "to_date", "to_number",
    "cast", "row_number", "rank", "dense_rank", "ntile", "lead", "lag",
    "first_value", "last_value", "nth_value", "string_agg", "group_concat",
    "array_agg", "bool_and", "bool_or", "every", "exists", "greatest", "least",
    "left", "right", "position", "char_length", "character_length", "octet_length",
}

_SQL_NON_COLUMN_WORDS: set[str] = _SQL_KEYWORDS | _SQL_BUILTINS

_FORBIDDEN_SQL_KEYWORDS: frozenset[str] = frozenset({
    "insert", "update", "delete", "drop", "alter", "create", "truncate",
    "grant", "revoke", "exec", "execute", "call", "attach", "detach",
    "pragma", "vacuum", "replace", "merge", "copy", "load", "into",
    "outfile", "dump", "shutdown", "set", "values", "do", "handler",
    "lock", "unlock", "kill", "output", "begin", "commit", "rollback",
    "savepoint", "use", "outputfile",
})

_IDENTIFIER_RE = re.compile(r"\b([A-Za-z_][\w$]*)\b")
_QUOTED_IDENT_RE = re.compile(r'"([^"]+)"|`([^`]+)`|\[([^\]]+)\]')
_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_CREATE_TABLE_START_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"(?P<table>(?:[\w$]+|\"[^\"]+\"|`[^`]+`|\[[^\]]+\])(?:\s*\.\s*(?:[\w$]+|\"[^\"]+\"|`[^`]+`|\[[^\]]+\]))?)"
    r"\s*\(",
    re.IGNORECASE,
)
_SIMPLE_TABLE_RE = re.compile(
    r"(?:^|[;\n\r])\s*(?:TABLE\s+)?(?P<table>[A-Za-z_][\w$]*)\s*\((?P<body>[^();]+)\)",
    re.IGNORECASE | re.MULTILINE,
)
_TABLE_REF_RE = re.compile(
    r"\b(?:JOIN|INTO|UPDATE)\s+"
    r"(?P<table>(?:[\w$]+|\"[^\"]+\"|`[^`]+`|\[[^\]]+\])(?:\s*\.\s*(?:[\w$]+|\"[^\"]+\"|`[^`]+`|\[[^\]]+\]))?)"
    r"(?:\s+(?:AS\s+)?(?P<alias>(?!(?:JOIN|INNER|LEFT|RIGHT|FULL|CROSS|OUTER|NATURAL|ON|USING|WHERE|GROUP|ORDER|HAVING|LIMIT|OFFSET|FETCH|UNION|INTERSECT|EXCEPT|SELECT|FROM|INTO|UPDATE|SET|VALUES|WHEN|THEN|ELSE|END|AND|OR|AS)\b)[A-Za-z_][\w$]*))?",
    re.IGNORECASE,
)
_FROM_KEYWORD_RE = re.compile(r"\bFROM\b", re.IGNORECASE)
_CLAUSE_BOUNDARY_RE = re.compile(
    r"\b(?:JOIN|INNER|LEFT|RIGHT|FULL|CROSS|NATURAL|OUTER|ON|USING|WHERE|GROUP|ORDER|HAVING|LIMIT|OFFSET|FETCH|UNION|INTERSECT|EXCEPT|SELECT|INTO|UPDATE|SET|VALUES|WINDOW|WITH)\b|;",
    re.IGNORECASE,
)
_FROM_ITEM_RE = re.compile(
    r"^\s*(?P<table>(?:[\w$]+|\"[^\"]+\"|`[^`]+`|\[[^\]]+\])(?:\s*\.\s*(?:[\w$]+|\"[^\"]+\"|`[^`]+`|\[[^\]]+\]))?)"
    r"(?:\s+(?:AS\s+)?(?P<alias>(?!(?:JOIN|INNER|LEFT|RIGHT|FULL|CROSS|OUTER|NATURAL|ON|USING|WHERE|GROUP|ORDER|HAVING|LIMIT|OFFSET|FETCH|UNION|INTERSECT|EXCEPT|SELECT|FROM|INTO|UPDATE|SET|VALUES|WHEN|THEN|ELSE|END|AND|OR|AS)\b)[A-Za-z_][\w$]*))?\s*$",
    re.IGNORECASE,
)
_FOREIGN_KEY_RE = re.compile(
    r"\bFOREIGN\s+KEY\s*\((?P<columns>[^)]+)\)\s*REFERENCES\b",
    re.IGNORECASE,
)
_REFERENCE_TARGET_RE = re.compile(
    r"\bREFERENCES\s+"
    r"(?P<table>(?:[\w$]+|\"[^\"]+\"|`[^`]+`|\[[^\]]+\])(?:\s*\.\s*(?:[\w$]+|\"[^\"]+\"|`[^`]+`|\[[^\]]+\]))?)",
    re.IGNORECASE,
)
_QUALIFIED_COL_RE = re.compile(
    r"(?P<qualifier>(?:[A-Za-z_][\w$]*|\"[^\"]+\"|`[^`]+`|\[[^\]]+\]))\s*\.\s*"
    r"(?P<column>(?:[A-Za-z_][\w$]*|\"[^\"]+\"|`[^`]+`|\[[^\]]+\])|\*)"
)
_COLUMN_CONSTRAINT_PREFIXES: set[str] = {
    "primary", "foreign", "unique", "check", "constraint", "index", "key",
}


@dataclass(frozen=True, slots=True)
class SchemaIdentifiers:
    """Known schema identifiers extracted from a schema context."""

    tables: dict[str, str]
    columns_by_table: dict[str, dict[str, str]]
    relationships: set[frozenset[str]]
    parse_confident: bool = True

    @property
    def normalized_tables(self) -> set[str]:
        """Return normalized table names."""
        return set(self.tables)

    def normalized_columns_for_table(self, table: str) -> set[str]:
        """Return normalized column names for a table."""
        return set(self.columns_by_table.get(_normalize_identifier(table), {}))

    @property
    def all_normalized_columns(self) -> set[str]:
        """Return all normalized column names across known tables."""
        columns: set[str] = set()
        for table_columns in self.columns_by_table.values():
            columns.update(table_columns)
        return columns

    def has_table(self, table: str) -> bool:
        """Return whether a table exists in the schema."""
        return _normalize_identifier(table) in self.tables

    def has_column(self, column: str, table: str | None = None) -> bool:
        """Return whether a column exists, optionally scoped to a table."""
        normalized_column = _normalize_identifier(column)
        if table is not None:
            return normalized_column in self.columns_by_table.get(_normalize_identifier(table), {})
        return normalized_column in self.all_normalized_columns


def _normalize_identifier(value: str) -> str:
    """Normalize an SQL identifier for case-insensitive comparison."""
    value = value.strip()
    if len(value) >= 2 and (
        (value[0] == '"' and value[-1] == '"')
        or (value[0] == "`" and value[-1] == "`")
        or (value[0] == "[" and value[-1] == "]")
    ):
        value = value[1:-1]
    if "." in value:
        value = value.split(".")[-1]
        value = _normalize_identifier(value)
    return value.strip().lower()


def _clean_identifier(value: str) -> str:
    """Return a display/original identifier without quotes."""
    value = value.strip()
    if len(value) >= 2 and (
        (value[0] == '"' and value[-1] == '"')
        or (value[0] == "`" and value[-1] == "`")
        or (value[0] == "[" and value[-1] == "]")
    ):
        return value[1:-1].strip()
    if "." in value:
        return _clean_identifier(value.split(".")[-1])
    return value


def _split_top_level_commas(text: str) -> list[str]:
    """Split a string by commas not nested inside parentheses."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    in_single_quote = False
    for index, char in enumerate(text):
        if char == "'" and not in_single_quote:
            in_single_quote = True
            current.append(char)
            continue
        if char == "'" and in_single_quote:
            current.append(char)
            # Handle escaped '' inside SQL strings.
            if index + 1 < len(text) and text[index + 1] == "'":
                continue
            in_single_quote = False
            continue
        if in_single_quote:
            current.append(char)
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        if char == "," and depth == 0:
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
            continue
        current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_matching_paren(text: str, open_index: int) -> int | None:
    """Return index of matching closing parenthesis for ``open_index``."""
    depth = 0
    in_single_quote = False
    for index in range(open_index, len(text)):
        char = text[index]
        if char == "'" and not in_single_quote:
            in_single_quote = True
            continue
        if char == "'" and in_single_quote:
            if index + 1 < len(text) and text[index + 1] == "'":
                continue
            in_single_quote = False
            continue
        if in_single_quote:
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _extract_create_table_definitions(text: str) -> list[tuple[str, str, int, int]]:
    """Extract CREATE TABLE definitions as (table, body, start, end)."""
    definitions: list[tuple[str, str, int, int]] = []
    for match in _CREATE_TABLE_START_RE.finditer(text):
        open_index = match.end() - 1
        close_index = _find_matching_paren(text, open_index)
        if close_index is None:
            continue
        body = text[open_index + 1 : close_index]
        definitions.append((match.group("table"), body, match.start(), close_index + 1))
    return definitions


def _extract_relationships(
    table_key: str,
    raw_body: str,
    *,
    allow_constraints: bool,
    tables: dict[str, str],
    columns_by_table: dict[str, dict[str, str]],
) -> set[frozenset[str]]:
    """Extract explicitly declared foreign-key relationships from a table body.

    Recognizes both table-level ``FOREIGN KEY (...) REFERENCES ...`` constraints
    and column-level ``... REFERENCES ...`` declarations. Relationships are
    never inferred from column names or JOIN syntax.
    """
    relationships: set[frozenset[str]] = set()
    if not allow_constraints:
        return relationships

    own_columns = columns_by_table.get(table_key, {})
    for item in _split_top_level_commas(raw_body):
        fk_match = _FOREIGN_KEY_RE.search(item)
        reference_match = _REFERENCE_TARGET_RE.search(item)
        if reference_match is None:
            continue
        if fk_match is not None:
            fk_columns = [
                _normalize_identifier(column)
                for column in _split_top_level_commas(fk_match.group("columns"))
            ]
            if not fk_columns or any(column not in own_columns for column in fk_columns):
                continue
        ref_table_key = _normalize_identifier(reference_match.group("table"))
        if not ref_table_key or ref_table_key == table_key or ref_table_key in _SQL_NON_COLUMN_WORDS:
            continue
        if ref_table_key in tables:
            relationships.add(frozenset({table_key, ref_table_key}))
    return relationships


def extract_schema_identifiers(schema_context: str) -> SchemaIdentifiers:
    """Extract known tables and columns from a schema context.

    Supports simple ``Table name(col, ...)`` and ``CREATE TABLE`` forms.
    Parsing is conservative: if no supported table definition is found, the
    result is marked as not parse-confident.

    Args:
        schema_context: Raw database schema/context supplied by the caller.

    Returns:
        Extracted schema identifiers.
    """
    tables: dict[str, str] = {}
    columns_by_table: dict[str, dict[str, str]] = {}
    relationships: set[frozenset[str]] = set()

    text = schema_context or ""
    matches_found = False

    create_definitions = _extract_create_table_definitions(text)
    create_spans = [(start, end) for _, _, start, end in create_definitions]
    for table_name, body, _, _ in create_definitions:
        matches_found = True
        _add_table_definition(tables, columns_by_table, table_name, body, allow_constraints=True)
    # Second pass so relationships can reference tables declared later.
    for table_name, body, _, _ in create_definitions:
        relationships.update(
            _extract_relationships(
                _normalize_identifier(table_name),
                body,
                allow_constraints=True,
                tables=tables,
                columns_by_table=columns_by_table,
            )
        )

    # Simple "Table users(id, name)" / "users(id, name)" definitions.
    for match in _SIMPLE_TABLE_RE.finditer(text):
        if any(start <= match.start() < end for start, end in create_spans):
            continue
        body = match.group("body").strip()
        if not body or re.search(r"\bselect\b", body, re.IGNORECASE):
            continue
        table_name = match.group("table")
        prefix = match.group(0).lstrip().lower()
        looks_like_table_def = prefix.startswith("table ") or _looks_like_column_list(body)
        if not looks_like_table_def:
            continue
        matches_found = True
        _add_table_definition(tables, columns_by_table, table_name, body, allow_constraints=False)

    parse_confident = matches_found and bool(tables)
    return SchemaIdentifiers(
        tables=tables,
        columns_by_table=columns_by_table,
        relationships=relationships,
        parse_confident=parse_confident,
    )


def _looks_like_column_list(body: str) -> bool:
    """Heuristic for whether a parenthesized body looks like a schema column list."""
    items = _split_top_level_commas(body)
    if not items:
        return False
    identifier_like = 0
    for item in items:
        token = item.strip().split()
        if token and re.fullmatch(r"[A-Za-z_][\w$]*", token[0]):
            identifier_like += 1
    return identifier_like == len(items)


def _add_table_definition(
    tables: dict[str, str],
    columns_by_table: dict[str, dict[str, str]],
    raw_table: str,
    raw_body: str,
    *,
    allow_constraints: bool,
) -> None:
    """Add a parsed table definition to identifier maps."""
    table_display = _clean_identifier(raw_table)
    table_key = _normalize_identifier(raw_table)
    if not table_key:
        return
    tables.setdefault(table_key, table_display)
    columns = columns_by_table.setdefault(table_key, {})

    for item in _split_top_level_commas(raw_body):
        column = _extract_column_name(item, allow_constraints=allow_constraints)
        if not column:
            continue
        col_key = _normalize_identifier(column)
        if col_key:
            columns.setdefault(col_key, _clean_identifier(column))


def _extract_column_name(item: str, *, allow_constraints: bool) -> str | None:
    """Extract a column name from a column/constraint definition."""
    item = item.strip()
    if not item:
        return None
    tokens = re.findall(r"[A-Za-z_][\w$]*|\"[^\"]+\"|`[^`]+`|\[[^\]]+\]", item)
    if not tokens:
        return None
    first = _normalize_identifier(tokens[0])
    if allow_constraints and first in _COLUMN_CONSTRAINT_PREFIXES:
        return None
    if first in _COLUMN_CONSTRAINT_PREFIXES:
        return None
    return tokens[0]


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Remove string literals and comments from SQL for identifier scanning."""
    sql = _BLOCK_COMMENT_RE.sub(" ", sql)
    sql = _LINE_COMMENT_RE.sub(" ", sql)
    sql = _STRING_LITERAL_RE.sub(" '' ", sql)
    return sql


def _extract_table_refs(sql: str) -> tuple[list[str], dict[str, str]]:
    """Extract referenced tables and aliases from SQL.

    Handles explicit JOIN/INTO/UPDATE references and comma-separated FROM
    clauses, including optional ``AS`` aliases.
    """
    tables: list[str] = []
    aliases: dict[str, str] = {}
    seen_tables: set[str] = set()
    cleaned = _strip_sql_literals_and_comments(sql)

    def _register(raw_table: str | None, raw_alias: str | None) -> None:
        if not raw_table:
            return
        table_key = _normalize_identifier(raw_table)
        if not table_key or table_key in _SQL_NON_COLUMN_WORDS:
            return
        if table_key not in seen_tables:
            seen_tables.add(table_key)
            tables.append(_clean_identifier(raw_table))
        if raw_alias:
            alias_key = _normalize_identifier(raw_alias)
            if alias_key and alias_key not in _SQL_NON_COLUMN_WORDS:
                aliases[alias_key] = table_key

    for from_match in _FROM_KEYWORD_RE.finditer(cleaned):
        boundary = _CLAUSE_BOUNDARY_RE.search(cleaned, from_match.end())
        segment = cleaned[from_match.end() : boundary.start() if boundary else len(cleaned)]
        for item in _split_top_level_commas(segment):
            item_match = _FROM_ITEM_RE.match(item)
            if item_match:
                _register(item_match.group("table"), item_match.group("alias"))

    for match in _TABLE_REF_RE.finditer(cleaned):
        _register(match.group("table"), match.group("alias"))

    return tables, aliases


def _extract_sql_identifiers(sql: str) -> list[str]:
    """Extract candidate identifiers from SQL text."""
    cleaned = _strip_sql_literals_and_comments(sql)
    identifiers = [_clean_identifier(m.group(0)) for m in _IDENTIFIER_RE.finditer(cleaned)]
    for match in _QUOTED_IDENT_RE.finditer(cleaned):
        value = next((g for g in match.groups() if g is not None), None)
        if value:
            identifiers.append(value)
    return identifiers


def _extract_qualified_columns(sql: str) -> list[tuple[str, str]]:
    """Extract qualified column references like table.column."""
    cleaned = _strip_sql_literals_and_comments(sql)
    refs: list[tuple[str, str]] = []
    for match in _QUALIFIED_COL_RE.finditer(cleaned):
        qualifier = _clean_identifier(match.group("qualifier"))
        column = _clean_identifier(match.group("column"))
        if column == "*":
            continue
        refs.append((qualifier, column))
    return refs


def validate_request(schema_context: str, question: str) -> list[str]:
    """Validate raw request inputs.

    Args:
        schema_context: Database schema/context supplied by the caller.
        question: Natural-language question supplied by the caller.

    Returns:
        A list of validation error messages. Empty when the request is valid.
    """
    errors: list[str] = []
    if not (schema_context or "").strip():
        errors.append("schema_context must not be empty or whitespace-only")
    if not (question or "").strip():
        errors.append("question must not be empty or whitespace-only")
    return errors


def is_read_only_single_statement(sql: str) -> bool:
    """Return whether SQL text is a single read-only SELECT statement.

    Comments, string literals, and quoted identifiers are masked before keyword
    scanning so that quoted text cannot bypass the check or cause false rejections.
    """
    cleaned = _strip_sql_literals_and_comments(sql or "").strip()
    cleaned = _QUOTED_IDENT_RE.sub(" quoted_ident ", cleaned)
    if not cleaned:
        return False
    if cleaned.endswith(";") or cleaned.endswith("; "):
        cleaned = cleaned.rstrip().rstrip(";").rstrip()
    if ";" in cleaned:
        return False
    tokens = _IDENTIFIER_RE.findall(cleaned.lower())
    if not tokens or tokens[0] not in {"select", "with"}:
        return False
    if "select" not in tokens:
        return False
    return not any(token in _FORBIDDEN_SQL_KEYWORDS for token in tokens)


def safe_refusal(explanation: str) -> SQLGenerationResult:
    """Build a safe refusal using the exact four output fields.

    Args:
        explanation: Clear reason why SQL cannot be safely generated.

    Returns:
        A validated safe-refusal :class:`SQLGenerationResult`.
    """
    return SQLGenerationResult(
        sql_query="",
        explanation=explanation,
        tables_used=[],
        conditions_applied=[],
    )


def _is_safe_refusal(result: SQLGenerationResult) -> bool:
    """Return whether a result is already a safe refusal."""
    return result.sql_query.strip() == "" and result.tables_used == [] and result.conditions_applied == []


def check_tables_used(result: SQLGenerationResult, schema: SchemaIdentifiers) -> list[str]:
    """Check that ``tables_used`` only contains known schema tables.

    Args:
        result: Structured generation result.
        schema: Extracted schema identifiers.

    Returns:
        Validation error messages for unknown or unsupported table references.
    """
    errors: list[str] = []
    for table in result.tables_used:
        if not schema.has_table(table):
            errors.append(f"Unknown table referenced in tables_used: {table}")
    return errors


def check_sql_references(result: SQLGenerationResult, schema: SchemaIdentifiers) -> list[str]:
    """Check SQL text for unknown table/column references.

    Args:
        result: Structured generation result.
        schema: Extracted schema identifiers.

    Returns:
        Validation error messages for unknown table/column references.
    """
    errors: list[str] = []
    sql = result.sql_query or ""
    cleaned = _strip_sql_literals_and_comments(sql)

    referenced_tables, aliases = _extract_table_refs(cleaned)
    known_tables = schema.normalized_tables

    for table in referenced_tables:
        if _normalize_identifier(table) not in known_tables:
            errors.append(f"Unknown table referenced in SQL: {table}")

    # Qualified references: alias.column or table.column.
    alias_to_table: dict[str, str] = {}
    for alias, table_key in aliases.items():
        if table_key in known_tables:
            alias_to_table[alias] = table_key
    for table_key in known_tables:
        alias_to_table.setdefault(table_key, table_key)

    for qualifier, column in _extract_qualified_columns(cleaned):
        qualifier_key = _normalize_identifier(qualifier)
        column_key = _normalize_identifier(column)
        if qualifier_key in alias_to_table:
            table_key = alias_to_table[qualifier_key]
            if not schema.has_column(column, table=table_key):
                errors.append(f"Unknown column referenced in SQL: {qualifier}.{column}")
            continue
        if qualifier_key in known_tables and not schema.has_column(column, table=qualifier_key):
            errors.append(f"Unknown column referenced in SQL: {qualifier}.{column}")

    # Unqualified identifier scan (conservative): only flag identifiers that are
    # neither SQL words/builtins nor known schema identifiers nor aliases/tables.
    known_columns = schema.all_normalized_columns
    known_identifiers = known_tables | known_columns | set(alias_to_table.keys())
    for identifier in _extract_sql_identifiers(cleaned):
        key = _normalize_identifier(identifier)
        if not key or key in _SQL_NON_COLUMN_WORDS or key in known_identifiers:
            continue
        if key.isdigit():
            continue
        errors.append(f"Unknown identifier referenced in SQL: {identifier}")

    seen: set[str] = set()
    unique_errors: list[str] = []
    for error in errors:
        if error not in seen:
            seen.add(error)
            unique_errors.append(error)
    return unique_errors


def validate_grounding(result: SQLGenerationResult, schema_context: str) -> list[str]:
    """Validate that a result is grounded in the supplied schema.

    Args:
        result: Structured generation result.
        schema_context: Raw database schema/context.

    Returns:
        Validation error messages. Empty when grounded.
    """
    schema = extract_schema_identifiers(schema_context)
    if not schema_context.strip():
        return ["schema_context must not be empty or whitespace-only"]
    if not schema.parse_confident:
        return [
            "Cannot reliably parse table/column information from the supplied schema context"
        ]

    errors: list[str] = []
    errors.extend(check_tables_used(result, schema))

    if result.sql_query.strip():
        if not is_read_only_single_statement(result.sql_query):
            errors.append("Only a single read-only SELECT query is allowed.")
        errors.extend(check_sql_references(result, schema))

        # Ensure tables_used is consistent with SQL refs when parsable.
        sql_tables, _aliases = _extract_table_refs(result.sql_query)
        sql_table_keys = {_normalize_identifier(t) for t in sql_tables}
        tables_used_keys = {_normalize_identifier(t) for t in result.tables_used}
        unknown_sql_tables = [t for t in sql_tables if _normalize_identifier(t) not in schema.normalized_tables]
        if not unknown_sql_tables:
            missing_in_tables_used = sql_table_keys - tables_used_keys
            for table_key in sorted(missing_in_tables_used):
                errors.append(
                    f"Table referenced in SQL but missing from tables_used: {schema.tables.get(table_key, table_key)}"
                )

            # Do not guess joins when multiple tables are used but no relationship
            # is explicitly declared in the schema.
            known_sql_tables = [key for key in sql_table_keys if key in schema.normalized_tables]
            if len(known_sql_tables) > 1:
                for index, left in enumerate(known_sql_tables):
                    for right in known_sql_tables[index + 1 :]:
                        if frozenset({left, right}) not in schema.relationships:
                            errors.append(
                                "Cannot safely use multiple tables because no relationship is explicitly declared in the supplied schema: "
                                f"{schema.tables.get(left, left)}, {schema.tables.get(right, right)}"
                            )
                            break
                    if errors and errors[-1].startswith("Cannot safely use multiple tables"):
                        break

    seen: set[str] = set()
    unique_errors: list[str] = []
    for error in errors:
        if error not in seen:
            seen.add(error)
            unique_errors.append(error)
    return unique_errors


def validate_result(
    result: SQLGenerationResult | dict[str, object],
    schema_context: str,
) -> SQLGenerationResult:
    """Validate a generation result against the supplied schema.

    Unsafe or ungrounded results are converted to a safe refusal that uses the
    exact four output fields.

    Args:
        result: Candidate result as a model or dict.
        schema_context: Raw database schema/context.

    Returns:
        A validated, schema-grounded :class:`SQLGenerationResult`, or a safe refusal.
    """
    try:
        parsed = result if isinstance(result, SQLGenerationResult) else SQLGenerationResult.model_validate(result)
    except ValidationError as exc:
        return safe_refusal(
            "Cannot generate SQL because the model output did not match the required schema: "
            + "; ".join(err.get("msg", "invalid output") for err in exc.errors()[:2])
        )

    if _is_safe_refusal(parsed):
        return parsed

    errors = validate_grounding(parsed, schema_context)
    if errors:
        return safe_refusal(
            "Cannot generate SQL because the request is not grounded in the supplied schema: "
            + errors[0]
        )

    return parsed
