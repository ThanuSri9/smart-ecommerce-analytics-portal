import sqlite3
import time
# closing() guarantees a connection is closed when the 'with' block ends.
from contextlib import closing
from pathlib import Path

# database.py is the ONLY door to the database, and it always asks the validator first.
from sql_validator import ALLOWED_SQLITE_FUNCTIONS, ALLOWED_TABLES, validate_sql

PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_DIR / "data" / "ecommerce.db"
QUERY_TIMEOUT_SECONDS = 5
MAX_LISTED_VALUES = 12
TABLE_ORDER = ["categories", "products", "customers", "orders", "order_items"]


class DatabaseError(Exception):
    pass


# SECOND safety layer. SQLite calls this function before EVERY small action
# and it answers OK or DENY. It still protects if the validator ever missed something.
def authorize(action, arg1, arg2, database_name, trigger):
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    # Reading a column is fine only if its table is on the allowlist.
    # This blocks sqlite_master and app_metadata.
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if arg1 in ALLOWED_TABLES else sqlite3.SQLITE_DENY
    # Calling a function is fine only if its name is on the allowed list.
    # '(arg2 or "")' means: use an empty text if arg2 is None, so .lower() never crashes.
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_OK if (arg2 or "").lower() in ALLOWED_SQLITE_FUNCTIONS else sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_DENY


# Opens the file so that WRITING IS IMPOSSIBLE (mode=ro).
def open_read_only(database_path):
    path = Path(database_path).resolve()
    if not path.exists():
        raise DatabaseError("The database file was not found. Run create_database.py first.")
    try:
        return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as error:
        raise DatabaseError(f"The database could not be opened: {error}")


# Layer on top of read-only: query_only, then the authorizer.
def connect_read_only(database_path=DATABASE_PATH):
    connection = open_read_only(database_path)
    # Set BEFORE the authorizer, because the authorizer denies PRAGMA statements.
    connection.execute("PRAGMA query_only = ON")
    connection.set_authorizer(authorize)
    return connection


# The function the rest of the app uses. Order matters:
# validate first, then open a read-only connection, then run.
def run_validated_query(sql, database_path=DATABASE_PATH, timeout_seconds=QUERY_TIMEOUT_SECONDS):
    # If the SQL is unsafe this raises UnsafeSqlError and nothing below runs.
    safe_sql = validate_sql(sql)
    with closing(connect_read_only(database_path)) as connection:
        # Time limit: the progress handler is called every 10,000 steps and returns True
        # once the deadline has passed, which makes SQLite stop the query.
        deadline = time.monotonic() + timeout_seconds
        connection.set_progress_handler(lambda: time.monotonic() > deadline, 10000)
        try:
            cursor = connection.execute(safe_sql)
            rows = cursor.fetchall()
            columns = [item[0] for item in cursor.description]
        except sqlite3.Error as error:
            # A stopped query shows up as 'interrupted'; it is turned into a friendly message.
            if "interrupted" in str(error).lower():
                raise DatabaseError("The query took too long and was stopped.")
            raise DatabaseError(str(error))
    return safe_sql, columns, rows


# Builds the plain-text description of the tables that the AI reads in its prompt.
def get_schema_description(database_path=DATABASE_PATH):
    lines = []
    with closing(open_read_only(database_path)) as connection:
        for table in TABLE_ORDER:
            row_count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            # A dictionary: column name -> 'table.column' it points to. Built with a dictionary comprehension.
            foreign_keys = {
                row[3]: f"{row[2]}.{row[4]}"
                for row in connection.execute(f"PRAGMA foreign_key_list({table})")
            }
            lines.append(f"Table {table} ({row_count} rows):")
            # PRAGMA table_info returns 6 values per column. '_' means that value is ignored.
            for _, name, column_type, _, _, primary_key in connection.execute(f"PRAGMA table_info({table})"):
                note = ""
                if primary_key:
                    note = " (primary key)"
                elif name in foreign_keys:
                    note = f" (foreign key to {foreign_keys[name]})"
                lines.append(f"  {name} {column_type}{note}")
                # For text columns the possible values are listed (for example order status),
                # so the AI uses the exact spelling.
                if column_type == "TEXT":
                    values = [
                        item[0]
                        for item in connection.execute(
                            f"SELECT DISTINCT {name} FROM {table} ORDER BY {name} LIMIT {MAX_LISTED_VALUES + 1}"
                        )
                    ]
                    if name != "email" and len(values) <= MAX_LISTED_VALUES:
                        lines.append("    possible values: " + ", ".join(f"'{value}'" for value in values))
    return "\n".join(lines)


def get_database_facts(database_path=DATABASE_PATH):
    with closing(open_read_only(database_path)) as connection:
        source = connection.execute("SELECT value FROM app_metadata WHERE key = 'data_source'").fetchone()
        latest = connection.execute("SELECT MAX(order_date) FROM orders").fetchone()
    return {
        "data_source": source[0] if source else "unknown",
        "latest_order_date": latest[0] if latest else None,
    }
