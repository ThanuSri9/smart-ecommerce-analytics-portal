import logging
import os
from pathlib import Path

import pandas as pd
# Streamlit turns this Python file into a web page. Every st.something() call draws something.
import streamlit as st

# The page only organises things. The real work lives in the other files imported here.
from ai_engine import AIServiceError, InvalidQuestionError, answer_question, build_llm, history_entry
from analytics import build_chart, get_kpis, is_currency_column
from database import DATABASE_PATH, DatabaseError, get_database_facts, get_schema_description
from sql_validator import MAX_ROWS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

APP_TITLE = "Smart E-Commerce & Inventory Analytics Portal"
# Use the ECOMMERCE_DB_PATH setting if present, otherwise the default database.
# The tests use this to point the page at a temporary database.
DB_PATH = Path(os.getenv("ECOMMERCE_DB_PATH", DATABASE_PATH))

EXAMPLE_QUESTIONS = [
    "Which products need restocking?",
    "What are the top 5 best-selling products?",
    "Show revenue by category",
    "Show monthly revenue for the last 12 months",
    "How many orders are still pending?",
    "Which products are out of stock?",
]

METRIC_DEFINITIONS = """
- **Revenue**: quantity x unit price for **Completed** orders only. Pending and cancelled orders are not counted.
- **Units sold**: quantity on Completed orders.
- **Estimated gross profit**: revenue minus quantity x estimated unit cost. It is always an estimate.
- **Low stock**: stock quantity below the product's reorder level.
- **Out of stock**: stock quantity of 0.
- The data has no discounts, taxes, shipping, returns or operating costs.
"""

GENERIC_ERROR = "Something unexpected went wrong. Please try again or rephrase the question."


# Streamlit re-runs this whole script on every click, so the AI client is built only ONCE
# and kept in session_state, which survives re-runs.
def get_llm():
    if "llm" not in st.session_state:
        try:
            st.session_state["llm"] = build_llm()
        except AIServiceError as error:
            return None, str(error)
        except Exception:
            logger.exception("Could not create the AI client")
            return None, "The AI client could not be created."
    return st.session_state["llm"], None


def show_results_table(columns, rows):
    frame = pd.DataFrame(rows, columns=columns)
    config = {
        name: st.column_config.NumberColumn(format="$%.2f")
        for name in columns
        if is_currency_column(name) and pd.api.types.is_numeric_dtype(frame[name])
    }
    st.dataframe(frame, hide_index=True, width="stretch", column_config=config)
    if len(rows) >= MAX_ROWS:
        st.caption(f"Results are limited to the first {MAX_ROWS:,} rows.")


# Findings, interpretation and suggestions are separate fields so each can be labelled as AI-written.
def show_explanation(explanation):
    st.markdown("**Key findings** (AI summary of the table above, please check against the results)")
    for finding in explanation.findings:
        st.markdown(f"- {finding}")
    st.markdown("**Interpretation** (AI-generated, not a verified fact)")
    st.write(explanation.interpretation)
    if explanation.recommendations:
        st.markdown("**Suggested actions** (AI-generated)")
        for item in explanation.recommendations:
            st.markdown(f"- {item}")


# Draws one saved answer. It is used for the new answer AND to redraw old ones on each re-run.
def show_answer(entry, index):
    notice = entry.get("notice")
    if notice:
        level, text = notice
        # Pick the function first (warning or error), then call it with the text.
        (st.warning if level == "warning" else st.error)(text)
        return

    result = entry["result"]
    if result["status"] != "ok":
        st.info(result["message"])
        return

    if result["assumption"]:
        st.caption(f"Assumption: {result['assumption']}")

    if not result["rows"]:
        st.info(result["message"])
    else:
        st.markdown("**Results from the database**")
        show_results_table(result["columns"], result["rows"])
        try:
            # The chart is wrapped in try/except: a chart problem must never hide the table.
            figure = build_chart(result["columns"], result["rows"])
        except Exception:
            logger.exception("Chart could not be built")
            figure = None
        if figure is not None:
            st.plotly_chart(figure, width="stretch", key=f"chart_{index}")
        if result["explanation"] is not None:
            show_explanation(result["explanation"])
        elif result["explanation_error"]:
            st.warning(f"The explanation is not available: {result['explanation_error']}")

    # Transparency: anyone can see the exact query behind the numbers.
    with st.expander("SQL query used"):
        st.code(result["sql"], language="sql")


# One new question, from typing to showing the answer.
def handle_question(llm, question):
    entry = {"question": question, "result": None, "notice": None}
    # 'with' draws everything indented below inside a chat bubble.
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Working on your question..."):
            try:
                schema = get_schema_description(DB_PATH)
                facts = get_database_facts(DB_PATH)
                # The big call: AI plan, validation, database, explanation (all in ai_engine.py).
                result = answer_question(llm, question, st.session_state["history"], schema, facts, DB_PATH)
                entry["result"] = result
                # Save a short summary for follow-up questions. Only successful results get here.
                st.session_state["history"].append(history_entry(question, result))
            except InvalidQuestionError as error:
                entry["notice"] = ("warning", str(error))
            except (AIServiceError, DatabaseError) as error:
                entry["notice"] = ("error", str(error))
            except Exception:
                logger.exception("Unexpected error while answering a question")
                entry["notice"] = ("error", GENERIC_ERROR)
        show_answer(entry, len(st.session_state["messages"]))
    # Then store it, because the next re-run will redraw everything from this list.
    st.session_state["messages"].append(entry)


# The page from top to bottom. It runs again on every click.
def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)

    if not DB_PATH.exists():
        st.error("The database file was not found. Run create_database.py first, then reload this page.")
        st.stop()

    # Create the two lists on the first run only. 'messages' redraws the screen;
    # 'history' is what the AI sees.
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("history", [])

    try:
        facts = get_database_facts(DB_PATH)
        kpis = get_kpis(DB_PATH)
    except Exception:
        logger.exception("Could not read the database")
        st.error("The database could not be read. Try rebuilding it with create_database.py --replace.")
        st.stop()

    llm, llm_problem = get_llm()

    st.info(facts["data_source"])
    # zip pairs each screen column with one KPI, so each KPI gets its own tile.
    for column, kpi in zip(st.columns(len(kpis)), kpis):
        column.metric(kpi["label"], kpi["text"])
    if llm is None:
        st.warning(f"Questions are turned off. {llm_problem}")

    with st.sidebar:
        st.header("Database")
        st.caption(f"Connected: {DB_PATH.name} | latest order {facts['latest_order_date']}")
        st.subheader("Example questions")
        for number, example in enumerate(EXAMPLE_QUESTIONS):
            # A click re-runs the script, so the example is stored in 'queued' and used on the next run.
            if st.button(example, key=f"example_{number}", disabled=llm is None, width="stretch"):
                st.session_state["queued"] = example
        st.subheader("Question history")
        # A placeholder filled at the END, so the newest question shows in the same run.
        history_box = st.container()
        # Empty both lists: the screen AND what the AI remembers. Then redraw.
        if st.button("Clear conversation"):
            st.session_state["messages"] = []
            st.session_state["history"] = []
            st.rerun()
        with st.expander("Metric definitions"):
            st.markdown(METRIC_DEFINITIONS)

    # Streamlit forgets the screen on every re-run, so every old answer is drawn again from 'messages'.
    for index, entry in enumerate(st.session_state["messages"]):
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            show_answer(entry, index)

    typed = st.chat_input("Ask about sales, products, customers or inventory", disabled=llm is None)
    # 'a or b' = use a if it is not empty. So a clicked example wins over typed text.
    question = st.session_state.pop("queued", None) or typed
    if question and llm is not None:
        handle_question(llm, question)

    with history_box:
        asked = [entry["question"] for entry in st.session_state["messages"]]
        if not asked:
            st.caption("No questions yet.")
        for number, text in enumerate(asked, start=1):
            st.caption(f"{number}. {text}")


# Streamlit runs this file as a script, so this last line starts everything.
main()
