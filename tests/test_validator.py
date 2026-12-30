"""Unit tests for schema-aware SQL validation."""

from text_to_sql_generator.schemas import SQLGenerationResult
from text_to_sql_generator.validator import (
    check_sql_references,
    check_tables_used,
    extract_schema_identifiers,
    safe_refusal,
    validate_grounding,
    validate_request,
    validate_result,
)


SIMPLE_SCHEMA = "Table users(id, name, age, city)"

CREATE_TABLE_SCHEMA = """
CREATE TABLE users (
    id INT,
    name VARCHAR(100),
    age INT,
    city VARCHAR(100)
);
"""


def test_extract_tables_and_columns_from_simple_schema() -> None:
    schema = extract_schema_identifiers(SIMPLE_SCHEMA)
    assert schema.parse_confident is True
    assert schema.has_table("users")
    assert schema.has_table("USERS")
    assert schema.normalized_columns_for_table("users") == {"id", "name", "age", "city"}
    assert schema.has_column("age", table="users")
    assert not schema.has_column("email", table="users")


def test_extract_tables_and_columns_from_create_table_schema() -> None:
    schema = extract_schema_identifiers(CREATE_TABLE_SCHEMA)
    assert schema.parse_confident is True
    assert schema.has_table("users")
    assert schema.normalized_columns_for_table("users") == {"id", "name", "age", "city"}
    assert schema.has_column("city")
    assert not schema.has_column("created_at")


def test_accept_sql_referencing_known_tables_and_columns() -> None:
    result = SQLGenerationResult(
        sql_query="SELECT id, name FROM users WHERE age > 25;",
        explanation="Retrieves users older than 25.",
        tables_used=["users"],
        conditions_applied=["age > 25"],
    )
    validated = validate_result(result, SIMPLE_SCHEMA)
    assert validated.sql_query == "SELECT id, name FROM users WHERE age > 25;"
    assert validated.tables_used == ["users"]
    assert validate_grounding(result, SIMPLE_SCHEMA) == []


def test_reject_unknown_table() -> None:
    result = SQLGenerationResult(
        sql_query="SELECT * FROM orders;",
        explanation="Retrieves orders.",
        tables_used=["orders"],
        conditions_applied=[],
    )
    validated = validate_result(result, SIMPLE_SCHEMA)
    assert validated.sql_query == ""
    assert validated.tables_used == []
    assert validated.conditions_applied == []
    assert "not grounded in the supplied schema" in validated.explanation
    assert "orders" in validated.explanation.lower()


def test_reject_unknown_column() -> None:
    result = SQLGenerationResult(
        sql_query="SELECT email FROM users;",
        explanation="Retrieves user emails.",
        tables_used=["users"],
        conditions_applied=[],
    )
    validated = validate_result(result, SIMPLE_SCHEMA)
    assert validated.sql_query == ""
    assert validated.tables_used == []
    assert validated.conditions_applied == []
    assert "email" in validated.explanation.lower()


def test_reject_empty_schema() -> None:
    errors = validate_request("   ", "Show all users")
    assert any("schema_context" in e for e in errors)

    result = SQLGenerationResult(
        sql_query="SELECT * FROM users;",
        explanation="ok",
        tables_used=["users"],
        conditions_applied=[],
    )
    validated = validate_result(result, "   ")
    assert validated.sql_query == ""
    assert validated.tables_used == []
    assert "schema" in validated.explanation.lower()


def test_reject_empty_question() -> None:
    errors = validate_request("Table users(id, name)", "   ")
    assert any("question" in e for e in errors)


def test_accept_valid_safe_refusal_result() -> None:
    refusal = SQLGenerationResult(
        sql_query="",
        explanation="Cannot generate SQL because the meaning of recent is not defined in the supplied database context.",
        tables_used=[],
        conditions_applied=[],
    )
    validated = validate_result(refusal, SIMPLE_SCHEMA)
    assert validated.model_dump() == refusal.model_dump()


def test_handle_sql_keywords_without_treating_them_as_columns() -> None:
    result = SQLGenerationResult(
        sql_query="SELECT name, COUNT(id) FROM users WHERE age > 25 GROUP BY name ORDER BY name DESC;",
        explanation="Counts users older than 25 grouped by name.",
        tables_used=["users"],
        conditions_applied=["age > 25"],
    )
    validated = validate_result(result, SIMPLE_SCHEMA)
    assert validated.sql_query == result.sql_query
    errors = check_sql_references(result, extract_schema_identifiers(SIMPLE_SCHEMA))
    assert errors == []


def test_check_tables_used_rejects_unknown_table() -> None:
    schema = extract_schema_identifiers(SIMPLE_SCHEMA)
    result = SQLGenerationResult(
        sql_query="SELECT * FROM users;",
        explanation="ok",
        tables_used=["users", "orders"],
        conditions_applied=[],
    )
    errors = check_tables_used(result, schema)
    assert any("orders" in e for e in errors)


def test_safe_refusal_uses_exact_four_fields() -> None:
    refusal = safe_refusal("Missing schema information.")
    assert set(refusal.model_dump().keys()) == {
        "sql_query",
        "explanation",
        "tables_used",
        "conditions_applied",
    }
    assert refusal.sql_query == ""

MULTI_TABLE_SCHEMA = "Table users(id, name, city); Table orders(id, user_id, total_amount)"


def test_extract_multiple_tables_from_semicolon_separated_schema() -> None:
    schema = extract_schema_identifiers(MULTI_TABLE_SCHEMA)
    assert schema.parse_confident is True
    assert schema.has_table("users")
    assert schema.has_table("orders")
    assert schema.normalized_columns_for_table("users") == {"id", "name", "city"}
    assert schema.normalized_columns_for_table("orders") == {"id", "user_id", "total_amount"}


def test_extract_multiple_tables_separated_by_newlines() -> None:
    schema_text = "Table users(id, name, city)\nTable orders(id, user_id, total_amount)"
    schema = extract_schema_identifiers(schema_text)
    assert schema.parse_confident is True
    assert schema.has_table("users")
    assert schema.has_table("orders")
    assert schema.has_column("user_id", table="orders")


def test_multi_table_join_is_refused_when_relationship_not_declared() -> None:
    result = SQLGenerationResult(
        sql_query="SELECT users.name, orders.total_amount FROM users JOIN orders ON users.id = orders.user_id;",
        explanation="Returns each user's name and order total.",
        tables_used=["users", "orders"],
        conditions_applied=["users.id = orders.user_id"],
    )
    validated = validate_result(result, MULTI_TABLE_SCHEMA)
    assert validated.sql_query == ""
    assert validated.tables_used == []
    assert validated.conditions_applied == []
    assert "relationship" in validated.explanation.lower()
    assert "not grounded" in validated.explanation.lower() or "cannot safely use multiple tables" in validated.explanation.lower()


def test_multi_table_create_table_with_explicit_foreign_key_allows_join() -> None:
    schema_text = """
    CREATE TABLE users (
        id INT PRIMARY KEY,
        name VARCHAR(100),
        city VARCHAR(100)
    );
    CREATE TABLE orders (
        id INT PRIMARY KEY,
        user_id INT REFERENCES users(id),
        total_amount INT
    );
    """
    result = SQLGenerationResult(
        sql_query="SELECT users.name, orders.total_amount FROM users JOIN orders ON users.id = orders.user_id;",
        explanation="Returns each user's name and order total.",
        tables_used=["users", "orders"],
        conditions_applied=["users.id = orders.user_id"],
    )
    validated = validate_result(result, schema_text)
    assert validated.sql_query == result.sql_query
    assert validated.tables_used == ["users", "orders"]


TABLE_LEVEL_FK_SCHEMA = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    name VARCHAR(100),
    city VARCHAR(100)
);
CREATE TABLE orders (
    id INT PRIMARY KEY,
    user_id INT,
    total_amount INT,
    FOREIGN KEY (user_id) REFERENCES users(id)
);
"""

NAMED_CONSTRAINT_FK_SCHEMA = """
CREATE TABLE users (id INT PRIMARY KEY, name VARCHAR(100));
CREATE TABLE orders (
    id INT PRIMARY KEY,
    user_id INT,
    total_amount INT,
    CONSTRAINT fk_orders_user FOREIGN KEY (user_id) REFERENCES users(id)
);
"""


def test_table_level_foreign_key_allows_explicit_join() -> None:
    schema = extract_schema_identifiers(TABLE_LEVEL_FK_SCHEMA)
    assert schema.relationships == {frozenset({"users", "orders"})}

    result = SQLGenerationResult(
        sql_query="SELECT users.name, orders.total_amount FROM users JOIN orders ON users.id = orders.user_id;",
        explanation="Returns each user's name and order total.",
        tables_used=["users", "orders"],
        conditions_applied=["users.id = orders.user_id"],
    )
    assert validate_result(result, TABLE_LEVEL_FK_SCHEMA).sql_query == result.sql_query


def test_named_constraint_foreign_key_allows_aliased_join() -> None:
    schema = extract_schema_identifiers(NAMED_CONSTRAINT_FK_SCHEMA)
    assert schema.relationships == {frozenset({"users", "orders"})}

    result = SQLGenerationResult(
        sql_query="SELECT u.name, o.total_amount FROM users AS u JOIN orders AS o ON u.id = o.user_id;",
        explanation="Returns each user's name and order total.",
        tables_used=["users", "orders"],
        conditions_applied=["u.id = o.user_id"],
    )
    validated = validate_result(result, NAMED_CONSTRAINT_FK_SCHEMA)
    assert validated.sql_query == result.sql_query
    assert validated.tables_used == ["users", "orders"]


def test_qualified_identifiers_are_checked_against_their_own_table() -> None:
    result = SQLGenerationResult(
        sql_query="SELECT users.name, orders.user_id FROM users JOIN orders ON users.id = orders.user_id;",
        explanation="Returns user names with order user ids.",
        tables_used=["users", "orders"],
        conditions_applied=["users.id = orders.user_id"],
    )
    assert validate_result(result, TABLE_LEVEL_FK_SCHEMA).sql_query == result.sql_query

    wrong_table = SQLGenerationResult(
        sql_query="SELECT users.user_id FROM users JOIN orders ON users.id = orders.user_id;",
        explanation="Invalid qualified column.",
        tables_used=["users", "orders"],
        conditions_applied=[],
    )
    validated = validate_result(wrong_table, TABLE_LEVEL_FK_SCHEMA)
    assert validated.sql_query == ""
    assert "users.user_id" in validated.explanation


def test_comma_separated_join_without_declared_relationship_is_refused() -> None:
    result = SQLGenerationResult(
        sql_query="SELECT users.name, orders.total_amount FROM users, orders WHERE users.id = orders.user_id;",
        explanation="Implicit join without declared relationship.",
        tables_used=["users", "orders"],
        conditions_applied=["users.id = orders.user_id"],
    )
    validated = validate_result(result, MULTI_TABLE_SCHEMA)
    assert validated.sql_query == ""
    assert validated.tables_used == []
    assert "relationship" in validated.explanation.lower()


def test_aliased_comma_join_without_declared_relationship_is_refused() -> None:
    result = SQLGenerationResult(
        sql_query="SELECT u.name, o.total_amount FROM users AS u, orders AS o WHERE u.id = o.user_id;",
        explanation="Aliased implicit join without declared relationship.",
        tables_used=["users", "orders"],
        conditions_applied=["u.id = o.user_id"],
    )
    validated = validate_result(result, MULTI_TABLE_SCHEMA)
    assert validated.sql_query == ""
    assert "relationship" in validated.explanation.lower()


def test_foreign_key_is_never_guessed_from_column_names() -> None:
    schema = extract_schema_identifiers(MULTI_TABLE_SCHEMA)
    assert schema.relationships == set()

    result = SQLGenerationResult(
        sql_query="SELECT u.name, o.total_amount FROM users u JOIN orders o ON u.id = o.user_id;",
        explanation="Join guessed from matching column names.",
        tables_used=["users", "orders"],
        conditions_applied=["u.id = o.user_id"],
    )
    validated = validate_result(result, MULTI_TABLE_SCHEMA)
    assert validated.sql_query == ""
    assert "relationship" in validated.explanation.lower()


def test_table_level_foreign_key_with_unknown_column_is_not_accepted() -> None:
    schema_text = """
    CREATE TABLE users (id INT PRIMARY KEY, name VARCHAR(100));
    CREATE TABLE orders (
        id INT PRIMARY KEY,
        FOREIGN KEY (missing_user_id) REFERENCES users(id)
    );
    """
    schema = extract_schema_identifiers(schema_text)
    assert schema.relationships == set()


def test_alias_keywords_are_not_treated_as_aliases() -> None:
    result = SQLGenerationResult(
        sql_query="SELECT users.name FROM users WHERE users.city = 'NY';",
        explanation="Returns names of users in NY.",
        tables_used=["users"],
        conditions_applied=["users.city = 'NY'"],
    )
    validated = validate_result(result, SIMPLE_SCHEMA)
    assert validated.sql_query == result.sql_query

    from text_to_sql_generator.validator import _extract_table_refs

    assert _extract_table_refs("SELECT * FROM users WHERE id = 1;") == (["users"], {})


def test_sql_functions_and_keywords_are_not_flagged_as_columns() -> None:
    result = SQLGenerationResult(
        sql_query=(
            "SELECT LOWER(name), COUNT(*), SUM(age), COALESCE(city, 'unknown'), "
            "ROUND(AVG(age), 2) FROM users WHERE age BETWEEN 18 AND 65 "
            "GROUP BY name ORDER BY name ASC LIMIT 10;"
        ),
        explanation="Aggregates known user columns.",
        tables_used=["users"],
        conditions_applied=["age BETWEEN 18 AND 65"],
    )
    validated = validate_result(result, SIMPLE_SCHEMA)
    assert validated.sql_query == result.sql_query
    assert check_sql_references(result, extract_schema_identifiers(SIMPLE_SCHEMA)) == []


def test_unknown_qualified_qualifier_is_refused() -> None:
    result = SQLGenerationResult(
        sql_query="SELECT x.name FROM users AS u;",
        explanation="Uses an undeclared qualifier.",
        tables_used=["users"],
        conditions_applied=[],
    )
    validated = validate_result(result, SIMPLE_SCHEMA)
    assert validated.sql_query == ""
    assert "x" in validated.explanation.lower()
