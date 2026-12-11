import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

# Tables generated queries may read.
ALLOWED_TABLES = {"categories", "products", "customers", "orders", "order_items"}


MAX_ROWS = 1000
MAX_SQL_LENGTH = 5000

# Allowed SQLGlot function types.
ALLOWED_FUNCTION_TYPES = {
    exp.Avg, exp.Count, exp.Max, exp.Min, exp.Sum,
    exp.Abs, exp.Round, exp.Coalesce, exp.Nullif, exp.Length, exp.Lower, exp.Upper,
    exp.Trim, exp.Substring, exp.Cast, exp.Case, exp.If, exp.Greatest, exp.Least,
    exp.Rank, exp.RowNumber, exp.DenseRank, exp.And, exp.Or, exp.Exists,
    exp.Date, exp.CurrentDate, exp.TimeToStr, exp.TsOrDsToTimestamp,
}
# Allowed functions SQLGlot parses by name.
ALLOWED_ANONYMOUS_FUNCTIONS = {"DATE", "DATETIME", "JULIANDAY", "STRFTIME"}

# Function names checked again by SQLite's authorizer.
ALLOWED_SQLITE_FUNCTIONS = {
    "avg", "count", "max", "min", "sum", "abs", "round", "coalesce", "ifnull", "nullif", "iif",
    "length", "lower", "upper", "trim", "ltrim", "rtrim", "substr", "substring", "like", "glob",
    "date", "datetime", "strftime", "julianday", "row_number", "rank", "dense_rank",
}


class UnsafeSqlError(ValueError):
    pass


def reject(message):
    raise UnsafeSqlError(message)


def parse_single_statement(sql):
    if not isinstance(sql, str) or not sql.strip():
        reject("The query is empty.")
    if len(sql) > MAX_SQL_LENGTH:
        reject("The query is too long.")
    try:
        # Ignore empty statements from extra semicolons.
        statements = [item for item in sqlglot.parse(sql, read="sqlite") if item is not None]
    except SqlglotError as error:
        reject(f"The query could not be parsed: {str(error)[:150]}")
    if len(statements) != 1:
        reject("Only one SELECT statement is allowed.")
    # The root tells us the main SQL operation.
    root = statements[0]
    # Set operations include UNION, INTERSECT, and EXCEPT.
    if not isinstance(root, (exp.Select, exp.SetOperation)):
        reject("Only SELECT queries are allowed.")
    return root


def visible_cte_names(table):
    """Find WITH aliases declared by enclosing queries."""
    names = set()
    # Walk up to find WITH aliases this table reference can use.
    node = table.parent
    while node is not None:
        clause = node.args.get("with_") or node.args.get("with")
        if clause is not None:
            names.update(cte.alias.lower() for cte in clause.expressions)
        node = node.parent
    return names


def check_tables(root, allowed_tables):
    for table in root.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            reject("Table functions are not allowed.")
        if table.args.get("db") or table.args.get("catalog"):
            reject("Schema-qualified table names are not allowed.")
        name = table.name.lower()
        if name not in allowed_tables and name not in visible_cte_names(table):
            reject(f"The query uses a table that is not allowed: {table.name}")


def check_nodes(root):
    for node in root.walk():
        if isinstance(node, (exp.Placeholder, exp.Parameter, exp.SessionParameter)):
            reject("Query parameters and placeholders are not allowed.")
        if isinstance(node, (exp.Values, exp.Unnest)):
            reject("VALUES lists and UNNEST are not allowed.")
        if isinstance(node, exp.With) and node.args.get("recursive"):
            reject("Recursive queries are not allowed.")
        if isinstance(node, exp.Select) and node.args.get("into"):
            reject("SELECT INTO is not allowed.")
        # Check generic function nodes by name instead of class.
        if isinstance(node, exp.Anonymous):
            if node.name.upper() not in ALLOWED_ANONYMOUS_FUNCTIONS:
                reject(f"The function is not allowed: {node.name}")
        elif isinstance(node, exp.Func) and type(node) not in ALLOWED_FUNCTION_TYPES:
            reject(f"The function is not allowed: {node.sql_name()}")


def enforce_limit(root, max_rows):
    # Add a missing limit or lower one above the cap.
    limit = root.args.get("limit")
    if limit is None:
        root.limit(max_rows, copy=False)
        return
    value = limit.expression
    if not (isinstance(value, exp.Literal) and value.is_int):
        reject("LIMIT must be a plain positive whole number.")
    number = int(value.name)
    if number < 1:
        reject("LIMIT must be a plain positive whole number.")
    if number > max_rows:
        root.limit(max_rows, copy=False)


def validate_sql(sql, allowed_tables=ALLOWED_TABLES, max_rows=MAX_ROWS):
    root = parse_single_statement(sql)
    check_tables(root, allowed_tables)
    check_nodes(root)
    enforce_limit(root, max_rows)
    # Rebuild the checked SQL without comments.
    return root.sql(dialect="sqlite", comments=False)
