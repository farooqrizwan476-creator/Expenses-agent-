import asyncio
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st
from agents import Runner

from main import Category, build_agent, init_db, query

CATEGORIES = list(Category.__args__)

st.set_page_config(page_title="Kharcha", layout="wide")
password = os.getenv("APP_PASSWORD")
if not password or st.text_input("Password", type="password") != password:
    st.info("Enter the password to continue.")
    st.stop()
    
init_db()
query("CREATE TABLE IF NOT EXISTS budgets (category TEXT PRIMARY KEY, amount REAL NOT NULL)")


def load() -> pd.DataFrame:
    rows = query("SELECT id, spent_on, category, description, amount FROM expenses "
                 "ORDER BY spent_on DESC, id DESC")
    return pd.DataFrame(rows, columns=["id", "date", "category", "description", "amount"])


st.title("EXPENSES")
data = load()
months = sorted({d[:7] for d in data["date"]} | {date.today().strftime("%Y-%m")}, reverse=True)
month = st.sidebar.selectbox("Month", months)

with st.sidebar.form("add", clear_on_submit=True):
    st.subheader("Add an expense")
    amount = st.number_input("Amount (Rs)", min_value=0.0, step=100.0)
    category = st.selectbox("Category", CATEGORIES)
    note = st.text_input("Description")
    day = st.date_input("Date", date.today())
    if st.form_submit_button("Add expense"):
        if amount > 0:
            query("INSERT INTO expenses (amount, category, description, spent_on) VALUES (?,?,?,?)",
                  (amount, category, note or category, day.isoformat()))
            st.rerun()
        else:
            st.error("Enter an amount above zero.")

current = data[data["date"].str.startswith(month)]
totals = current.groupby("category", as_index=False)["amount"].sum()
overview, history, budgets, chat = st.tabs(["Overview", "Expenses", "Budgets", "Ask your agent"])

with overview:
    if current.empty:
        st.info("No expenses this month. Add one from the sidebar or tell your agent.")
    else:
        a, b, c = st.columns(3)
        a.metric("Spent this month", f"Rs {current['amount'].sum():,.0f}")
        b.metric("Number of expenses", len(current))
        c.metric("Top category", totals.loc[totals["amount"].idxmax(), "category"].title())
        left, right = st.columns(2)
        left.subheader("Spending by day")
        daily = current.groupby("date", as_index=False)["amount"].sum()
        left.altair_chart(alt.Chart(daily).mark_bar(color="#0f766e").encode(
            x=alt.X("date:O", title=None), y=alt.Y("amount:Q", title="Rs")),
            width="stretch")
        right.subheader("Where it went")
        right.altair_chart(alt.Chart(totals).mark_bar(color="#d97706").encode(
            x=alt.X("amount:Q", title="Rs"), y=alt.Y("category:N", sort="-x", title=None)),
            width="stretch")

with history:
    st.dataframe(current, hide_index=True, width="stretch")
    st.download_button("Download CSV", current.to_csv(index=False), f"expenses-{month}.csv")
    if not current.empty:
        labels = {r.id: f"{r.date}, {r.description}, Rs {r.amount:,.0f}" for r in current.itertuples()}
        chosen = st.selectbox("Expense to delete", list(labels), format_func=labels.get)
        if st.button("Delete expense"):
            query("DELETE FROM expenses WHERE id = ?", (int(chosen),))
            st.rerun()

with budgets:
    limits = dict(query("SELECT category, amount FROM budgets"))
    spent = dict(zip(totals["category"], totals["amount"]))
    pick = st.selectbox("Budget category", CATEGORIES)
    limit = st.number_input("Monthly limit (Rs)", min_value=0.0, step=500.0, value=limits.get(pick, 0.0))
    if st.button("Save budget"):
        query("INSERT OR REPLACE INTO budgets VALUES (?,?)", (pick, limit))
        st.rerun()
    for name, cap in limits.items():
        if cap > 0:
            used = spent.get(name, 0)
            warn = " (over budget)" if used > cap else ""
            st.progress(min(used / cap, 1.0), f"{name.title()}: Rs {used:,.0f} of Rs {cap:,.0f}{warn}")

with chat:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("messages", [])
    log = st.container()
    text = st.chat_input("I spent 500 rupees on lunch")
    if text:
        try:
            with st.spinner("Thinking..."):
                items = st.session_state.history + [{"role": "user", "content": text}]
                result = asyncio.run(Runner.run(build_agent(), items))
            st.session_state.history = result.to_input_list()
            st.session_state.messages += [("user", text), ("assistant", str(result.final_output))]
            st.rerun()
        except (Exception, SystemExit) as e:
            st.error(f"The agent could not reply: {e}")
    for role, message in st.session_state.messages:
        log.chat_message(role).text(message)