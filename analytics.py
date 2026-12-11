import re

# pandas holds a result as a table (DataFrame); plotly draws the charts.
import pandas as pd
import plotly.express as px

# Even the dashboard numbers go through run_validated_query, so they are validated too.
from database import DATABASE_PATH, run_validated_query

# Chart rules in one place: no chart above 30 rows, at most 6 pie slices,
# vertical bars up to 8 labels, at most 3 measures per chart.
MAX_CHART_CATEGORIES = 30
MAX_PIE_SLICES = 6
MAX_BAR_LABELS_VERTICAL = 8
MAX_MEASURES = 3

# The 5 headline numbers. Each one is (label, SQL, how to display it).
KPI_QUERIES = [
    (
        # Revenue counts ONLY Completed orders: quantity x unit price, summed.
        # COALESCE(..., 0) gives 0 instead of an empty value when there are no rows.
        "Revenue",
        "SELECT COALESCE(SUM(i.quantity * i.unit_price), 0) FROM order_items i "
        "JOIN orders o ON o.order_id = i.order_id WHERE o.status = 'Completed'",
        "currency",
    ),
    ("Completed orders", "SELECT COUNT(*) FROM orders WHERE status = 'Completed'", "number"),
    (
        "Units sold",
        "SELECT COALESCE(SUM(i.quantity), 0) FROM order_items i "
        "JOIN orders o ON o.order_id = i.order_id WHERE o.status = 'Completed'",
        "number",
    ),
    ("Pending orders", "SELECT COUNT(*) FROM orders WHERE status = 'Pending'", "number"),
    # Low stock means stock is below the reorder level (strictly less than).
    ("Low-stock products", "SELECT COUNT(*) FROM products WHERE stock_quantity < reorder_level", "number"),
]


def format_value(value, kind):
    if kind == "currency":
        return f"${value:,.2f}"
    return f"{value:,.0f}"


# Runs each KPI query and returns a list the page can draw as tiles.
def get_kpis(database_path=DATABASE_PATH):
    kpis = []
    for label, sql, kind in KPI_QUERIES:
        _, _, rows = run_validated_query(sql, database_path)
        # Each KPI query returns one row with one value: first row, first column.
        value = rows[0][0]
        kpis.append({"label": label, "value": value, "text": format_value(value, kind)})
    return kpis


def pretty_name(column):
    words = [("ID" if word.lower() == "id" else word.capitalize()) for word in column.split("_") if word]
    return " ".join(words)


NOT_MONEY_WORDS = {
    "percent", "percentage", "pct", "share", "margin", "ratio", "rate", "count", "number",
    "qty", "quantity", "units", "days", "orders", "growth",
}


# Guesses from the column NAME whether to show a $ sign.
# The '&' finds words shared by two sets.
def is_currency_column(column):
    name = column.lower()
    if "percent" in name or NOT_MONEY_WORDS & set(name.split("_")):
        return False
    return any(word in name for word in ["revenue", "price", "cost", "profit", "sales", "amount", "value"])


def is_id_column(column):
    name = column.lower()
    return name == "id" or name.endswith("_id")


# True only if EVERY value looks like 2026-03 or 2026-03-15 (\d{4} = four digits).
def is_date_like(values):
    return all(re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", value) for value in values)


# Decides which column is the label (x axis) and which are the measures (numbers).
def pick_columns(frame, columns):
    # Measures = numeric columns that are not IDs (list comprehension with a condition).
    measures = [
        name for name in columns
        if pd.api.types.is_numeric_dtype(frame[name]) and not is_id_column(name)
    ]
    labels = [name for name in columns if name not in measures and not is_id_column(name)]
    if not measures:
        return None, []
    if labels:
        return labels[0], measures[:MAX_MEASURES]
    id_columns = [name for name in columns if is_id_column(name)]
    return (id_columns[0] if id_columns else None), measures[:MAX_MEASURES]


# Chooses a chart type from the SHAPE of the result. Returns None if no chart makes sense.
def build_chart(columns, rows):
    # One row is pointless to chart; more than 30 rows is unreadable.
    if len(rows) < 2 or len(rows) > MAX_CHART_CATEGORIES:
        return None
    frame = pd.DataFrame(rows, columns=columns)
    label, measures = pick_columns(frame, columns)
    if label is None:
        return None

    frame[label] = frame[label].astype(str)
    names = {name: pretty_name(name) for name in columns}
    first = measures[0]

    # Share of a whole (name has percent/share/pct) with few rows: a donut chart.
    if len(measures) == 1 and len(rows) <= MAX_PIE_SLICES and any(
        word in first.lower() for word in ["percent", "share", "pct"]
    ):
        figure = px.pie(frame, names=label, values=first, hole=0.4, labels=names)
        return figure

    horizontal = False
    # Dates on the label axis: a line chart sorted by date.
    if is_date_like(frame[label]):
        figure = px.line(frame.sort_values(label), x=label, y=measures, markers=True, labels=names)
    # Many rows: horizontal bars so long names stay readable.
    elif len(rows) > MAX_BAR_LABELS_VERTICAL:
        horizontal = True
        figure = px.bar(
            frame.sort_values(first, ascending=True), x=measures, y=label,
            orientation="h", barmode="group", labels=names,
        )
    else:
        figure = px.bar(frame, x=label, y=measures, barmode="group", labels=names)

    figure.update_layout(legend_title_text="", showlegend=len(measures) > 1, margin={"t": 30})
    # Add a $ to the axis only if EVERY plotted measure looks like money.
    if all(is_currency_column(name) for name in measures):
        if horizontal:
            figure.update_xaxes(tickprefix="$")
        else:
            figure.update_yaxes(tickprefix="$")
    axis_title = pretty_name(first) if len(measures) == 1 else ""
    if horizontal:
        figure.update_xaxes(title_text=axis_title)
    else:
        figure.update_yaxes(title_text=axis_title)
    return figure
