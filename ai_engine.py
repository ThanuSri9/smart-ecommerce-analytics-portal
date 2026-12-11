import logging
import os
import re
from pathlib import Path
from typing import Literal, Optional

import sqlglot
# dotenv reads the secret API key from the .env file, so the key is never written in the code.
from dotenv import load_dotenv
# LangChain gives one common way to talk to Gemini: a system message (rules) and a human message (the question).
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
# Pydantic defines a typed 'form' the AI must fill in (QueryPlan, Explanation).
from pydantic import BaseModel, Field
from sqlglot import exp

# ai_engine never opens the database itself. It always goes through run_validated_query.
from database import DATABASE_PATH, DatabaseError, run_validated_query
from sql_validator import UnsafeSqlError

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_NAME = "gemini-3.6-flash"
FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.1-flash-lite"]
REQUEST_TIMEOUT_SECONDS = 30
KEY_REJECTED_MESSAGE = "The AI service rejected the API key. Check GOOGLE_API_KEY in the .env file."
# Limits that keep prompts small: 500 characters per question,
# the last 4 history entries, and 30 result rows sent for explanation.
MAX_QUESTION_LENGTH = 500
HISTORY_TURNS = 4
ROWS_SENT_FOR_EXPLANATION = 30

# The rules for the AI's FIRST job: turn the question into ONE read-only SELECT.
# It also has the metric definitions, so 'revenue' always means Completed orders only.
PLAN_INSTRUCTIONS = """You turn a business question into one read-only SQLite query for an e-commerce database.

Rules:
- Return action "sql" with a single SELECT statement. Never write INSERT, UPDATE, DELETE, DROP, PRAGMA or any other statement.
- Use only the tables and columns in the schema below. Do not invent columns.
- Do not select customer email addresses unless the question clearly asks for them.
- Use clear column aliases such as total_revenue or units_sold. Always include a descriptive name column (product name, category name, month) next to numbers, not only IDs.
- If the question is too vague to answer, return action "clarify" and put one short question in message.
- If the data cannot answer the question (for example profit after tax, shipping, returns, discounts, operating costs, or topics outside this database), return action "unanswerable" and explain in message what is missing. Do not guess.
- Do not use "unanswerable" when the measure can be derived from the tables. Rates, shares, rankings, averages and "days of stock left" can be calculated from order dates, order_items quantities and stock_quantity. Calculate them, choose a sensible definition, and state it in assumption (for example: sales rate = units sold in Completed orders over the last 90 days divided by 90 days; days of stock left = stock_quantity divided by that daily rate; treat products with no sales as not at risk).
- If you had to make an assumption (for example what "recently" means), put it in assumption in one sentence.
- Follow-up questions such as "those", "the top five" or "which of them" refer to the previous questions and queries listed under conversation history.

Metric definitions (always use these):
- Revenue = SUM(order_items.quantity * order_items.unit_price) for orders with status 'Completed' only. Pending and Cancelled orders are not revenue.
- Units sold = SUM(order_items.quantity) for Completed orders.
- Estimated gross profit = revenue - SUM(quantity * products.estimated_unit_cost), for Completed orders. Always call it estimated.
- Low stock = products.stock_quantity < products.reorder_level. Out of stock = stock_quantity = 0.
- Best sellers are ranked by units sold unless the question says revenue.
- For threshold questions such as "the smallest number of top products that make up 80% of revenue", rank by the measure, compute the running total with a window function, and keep every row whose PREVIOUS running total is still below the threshold. That includes the row that crosses the threshold, so the kept rows together reach at least the threshold. State this in assumption.
- Dates are stored as text in YYYY-MM-DD form. Use strftime and date functions for months and ranges.
- The data has no discounts, taxes, shipping, returns or operating costs.
- "Today" for this data is the latest order date given below. Resolve words like "last month" or "this year" from that date.
"""

# The rules for the AI's SECOND job: explain the rows.
# Facts, interpretation and recommendations are kept apart so the page can label which parts are opinion.
EXPLANATION_INSTRUCTIONS = """You explain the result of a database query to a business owner.

You are given the question, the SQL and the result rows. Write three separate parts:
- findings: short factual statements that come directly from the numbers shown. Use the exact figures. Say nothing here that is not in the rows.
- interpretation: one or two sentences about what the numbers may mean. This is your reading, not a verified fact, so word it carefully.
- recommendations: up to three practical suggested actions. These are suggestions, not facts.

Rules:
- Revenue means Completed orders only. Any profit figure is an estimate based on estimated unit costs; say so.
- The data is sample data. Do not claim real-world causes. Do not invent numbers that are not in the rows.
- If only part of the result was shown to you, say that the findings cover the first rows only.
- Keep every part short and plain.
"""


# Structured output: the AI must return exactly these fields, not free text.
# Literal[...] means action can only be one of the three words.
class QueryPlan(BaseModel):
    action: Literal["sql", "clarify", "unanswerable"]
    # Optional means the field may be empty (None), for example when the action is 'clarify'.
    sql: Optional[str] = Field(default=None, description="One SQLite SELECT statement when action is sql")
    message: Optional[str] = Field(default=None, description="Question or explanation when action is not sql")
    assumption: Optional[str] = Field(default=None, description="Assumption made, if any")


class Explanation(BaseModel):
    findings: list[str] = Field(description="Facts taken directly from the rows")
    interpretation: str = Field(description="What the numbers may mean")
    recommendations: list[str] = Field(description="Suggested actions")


# Two error types: AIServiceError = the AI service failed; InvalidQuestionError = the user's question is bad.
class AIServiceError(Exception):
    pass


class InvalidQuestionError(ValueError):
    pass


# Errors are often wrapped inside other errors. This collects the whole chain
# (max 10, and no repeats) to find the real cause.
def error_chain(error):
    chain = []
    while error is not None and error not in chain and len(chain) < 10:
        chain.append(error)
        error = error.__cause__ or error.__context__
    return chain


# Turns a technical error into one friendly sentence by looking at status codes and keywords.
def describe_ai_error(error):
    chain = error_chain(error)
    text = " ".join(str(item) for item in chain).lower()
    type_names = " ".join(type(item).__name__ for item in chain).lower()
    codes = [item.code for item in chain if isinstance(getattr(item, "code", None), int)]
    logger.warning("AI service error: %s: %s", type(error).__name__, str(error)[:300])

    # 401/403 or these words mean the API key was rejected, so retrying other models is pointless.
    key_words = ["api key not valid", "api_key_invalid", "access_token_type_unsupported", "unauthenticated", "permission_denied"]
    if 401 in codes or 403 in codes or any(word in text for word in key_words):
        return KEY_REJECTED_MESSAGE
    if 429 in codes or "resource_exhausted" in text or "quota" in text:
        return "The AI service is busy or the free quota is used up. Please wait a minute and try again."
    if any(code in codes for code in (500, 502, 503, 504)) or "unavailable" in text or "overloaded" in text:
        return "The AI service is temporarily unavailable. Please try again shortly."
    if any(word in type_names + text for word in ["connect", "timeout", "timed out", "name resolution"]):
        return "Could not reach the AI service. Check your internet connection and try again."
    return "The AI service returned an error. Please try again."


# Creates the list of AI clients: the first choice, then the fallbacks.
def build_llm():
    # override=True: the value in .env wins over an old Windows environment variable.
    load_dotenv(PROJECT_DIR / ".env", override=True)
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise AIServiceError(
            "No API key was found. Create a .env file in the project folder containing GOOGLE_API_KEY=your_key."
        )
    first_choice = os.getenv("GEMINI_MODEL") or MODEL_NAME
    names = [first_choice] + [name for name in FALLBACK_MODELS if name != first_choice]
    return [
        ChatGoogleGenerativeAI(model=name, api_key=api_key, max_retries=1, timeout=REQUEST_TIMEOUT_SECONDS)
        for name in names
    ]


# Checks the user's text BEFORE any AI call, so a bad question costs nothing.
def clean_question(question):
    # 'question or ""' avoids a crash when question is None; strip() removes spaces at both ends.
    question = (question or "").strip()
    if not question:
        raise InvalidQuestionError("Please type a question.")
    if len(question) > MAX_QUESTION_LENGTH:
        raise InvalidQuestionError(f"Please keep the question under {MAX_QUESTION_LENGTH} characters.")
    return question


# A SHORT summary of one answered question. The rows are NOT stored, only the SQL, columns and row count.
def history_entry(question, result):
    entry = {"question": question, "status": result["status"]}
    if result["status"] == "ok":
        entry["sql"] = result["sql"]
        entry["columns"] = result["columns"]
        entry["row_count"] = len(result["rows"])
    else:
        entry["message"] = result.get("message")
    return entry


# Turns the last 4 summaries into text for the prompt, so the AI understands follow-ups like 'those'.
def format_history(history):
    # [-4:] means 'the last 4 items'.
    recent = (history or [])[-HISTORY_TURNS:]
    if not recent:
        return "No earlier questions."
    lines = []
    for number, entry in enumerate(recent, start=1):
        lines.append(f"{number}. Question: {entry['question']}")
        if entry.get("sql"):
            lines.append(f"   SQL: {entry['sql']}")
            lines.append(f"   Returned {entry['row_count']} rows with columns: {', '.join(entry['columns'])}")
        elif entry.get("message"):
            lines.append(f"   Assistant replied ({entry['status']}): {entry['message']}")
    return "\n".join(lines)


# The ONLY place that talks to Gemini. Tries each model until one answers.
def call_model(llm, schema, system_text, human_text):
    messages = [SystemMessage(content=system_text), HumanMessage(content=human_text)]
    models = llm if isinstance(llm, list) else [llm]
    last_error = None
    for model in list(models):
        try:
            # Ask the model to fill in the typed form (QueryPlan or Explanation).
            answer = model.with_structured_output(schema).invoke(messages)
            # The model that worked moves to the front, so next time it is tried first.
            models.remove(model)
            models.insert(0, model)
            return answer
        except Exception as error:
            last_error = error
            # A rejected key stops the loop at once. Other errors move on to the next model.
            if describe_ai_error(error) == KEY_REJECTED_MESSAGE:
                break
    raise AIServiceError(describe_ai_error(last_error)) from last_error


def plan_system_text(schema_description, facts):
    return (
        PLAN_INSTRUCTIONS
        + f"\nDatabase facts:\n- Data source: {facts['data_source']}\n- Latest order date: {facts['latest_order_date']}\n"
        + f"\nSchema:\n{schema_description}"
    )


# AI job 1: ask for a plan (action, sql, message, assumption).
def make_plan(llm, question, history, schema_description, facts, failed_sql=None, failure=None):
    text = f"Conversation history:\n{format_history(history)}\n\nQuestion: {question}"
    # Retry mode: the previous query and the reason it failed are added,
    # so the AI can correct itself.
    if failed_sql:
        text += (
            f"\n\nYour previous query was not accepted.\nQuery: {failed_sql}\nProblem: {failure}\n"
            "Write a corrected single SELECT query, or explain why the question cannot be answered."
        )
    plan = call_model(llm, QueryPlan, plan_system_text(schema_description, facts), text)
    if plan is None:
        raise AIServiceError("The AI service returned an empty answer. Please try again.")
    return plan


EMAIL_PATTERN = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")


def projection_reads_email(projection):
    return any(column.name.lower() == "email" for column in projection.find_all(exp.Column))


def output_selects(node):
    if isinstance(node, exp.Select):
        return [node]
    if isinstance(node, exp.SetOperation):
        return output_selects(node.left) + output_selects(node.right)
    return []


# Privacy, layer 3: reads the SQL itself to find which OUTPUT columns come from email,
# even if the AI renamed them, for example email AS contact.
def email_protection(sql):
    """Return (output positions that read the email column, whether every value must be withheld)."""
    try:
        root = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return set(), True
    outputs = output_selects(root)
    positions = set()
    for select in outputs:
        for index, projection in enumerate(select.expressions):
            if projection_reads_email(projection):
                positions.add(index)
    output_ids = {id(select) for select in outputs}
    nested = any(
        id(select) not in output_ids and any(projection_reads_email(item) for item in select.expressions)
        for select in root.find_all(exp.Select)
    )
    return positions, nested


# The privacy gate. Decides which columns and rows may go to the AI.
# This covers RESULT ROWS only; the question text and SQL text are still sent.
def rows_for_explanation(columns, rows, sql=None):
    """Columns and rows that may be sent to the AI. Customer emails are never included."""
    # Layer 1: any column whose NAME contains 'email'.
    hidden = {index for index, name in enumerate(columns) if "email" in name.lower()}
    if sql:
        positions, withhold_all = email_protection(sql)
        if withhold_all:
            return [], []
        hidden |= positions
    sample = rows[:ROWS_SENT_FOR_EXPLANATION]
    for index in range(len(columns)):
        # Layer 4: last safety net, hide any column whose VALUES look like an email address.
        if any(isinstance(row[index], str) and EMAIL_PATTERN.search(row[index]) for row in sample):
            hidden.add(index)
    keep = [index for index in range(len(columns)) if index not in hidden]
    shown = [[row[index] for index in keep] for row in sample]
    return [columns[index] for index in keep], shown


# AI job 2: explain the rows.
def explain_result(llm, question, sql, columns, rows):
    shown_columns, shown_rows = rows_for_explanation(columns, rows, sql)
    if shown_columns:
        lines = [" | ".join(shown_columns)] + [" | ".join(str(value) for value in row) for row in shown_rows]
    else:
        lines = ["(Result values withheld because they may contain personal data.)"]
    text = (
        f"Question: {question}\nSQL: {sql}\n"
        f"Total rows returned: {len(rows)} (showing {len(shown_rows)})\n\nResult:\n" + "\n".join(lines)
    )
    explanation = call_model(llm, Explanation, EXPLANATION_INSTRUCTIONS, text)
    if explanation is None:
        raise AIServiceError("The AI service returned an empty explanation.")
    return explanation


# Tries to run the plan's SQL. Returns (result, None) on success or (None, reason) on failure.
def run_plan(plan, database_path, run_query):
    if not plan.sql or not plan.sql.strip():
        return None, "The plan did not contain a query."
    try:
        return run_query(plan.sql, database_path), None
    except (UnsafeSqlError, DatabaseError) as error:
        return None, str(error)


# The main function of this file. The page calls this and gets one result dictionary back.
# run_query is a parameter so tests can replace it.
def answer_question(llm, question, history, schema_description, facts,
                    database_path=DATABASE_PATH, run_query=run_validated_query):
    question = clean_question(question)
    llm = list(llm) if isinstance(llm, list) else llm
    plan = make_plan(llm, question, history, schema_description, facts)

    # 'clarify' or 'unanswerable': return the message at once. No SQL, no database, no explanation call.
    if plan.action != "sql":
        status = plan.action
        default = "Could you give more detail?" if status == "clarify" else "The database cannot answer that question."
        return {"status": status, "message": plan.message or default}

    outcome, problem = run_plan(plan, database_path, run_query)
    if outcome is None:
        # Failed? Tell the AI why and give it ONE more try.
        logger.info("Query rejected or failed, retrying once: %s", problem)
        retry = make_plan(llm, question, history, schema_description, facts, plan.sql, problem)
        if retry.action != "sql":
            return {"status": retry.action, "message": retry.message or "The database cannot answer that question."}
        plan = retry
        outcome, problem = run_plan(plan, database_path, run_query)
        if outcome is None:
            raise AIServiceError("I could not turn that question into a safe, working query. Please try rephrasing it.")

    safe_sql, columns, rows = outcome
    result = {
        "status": "ok", "question": question, "sql": safe_sql, "columns": columns, "rows": rows,
        "assumption": plan.assumption, "message": None, "explanation": None, "explanation_error": None,
    }
    # No rows: skip the explanation call, because there is nothing to explain.
    if not rows:
        result["message"] = "The query ran successfully but returned no rows."
        return result
    try:
        # Step 5: ask the AI to explain. If this fails, the rows are still returned
        # and only the explanation is missing.
        result["explanation"] = explain_result(llm, question, safe_sql, columns, rows)
    except AIServiceError as error:
        result["explanation_error"] = str(error)
    return result
