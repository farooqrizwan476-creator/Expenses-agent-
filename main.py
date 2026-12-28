import asyncio
import os
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import (Agent, OpenAIChatCompletionsModel, Runner, SQLiteSession,
                    function_tool, set_tracing_disabled)

load_dotenv()
DB = Path(__file__).with_name("expenses.db")
Category = Literal["food", "groceries", "transport", "bills", "shopping",
                   "health", "education", "entertainment", "other"]


def query(sql: str, params: tuple = ()) -> list[tuple]:
    with closing(sqlite3.connect(DB)) as con, con:
        return con.execute(sql, params).fetchall()


def init_db() -> None:
    query("""CREATE TABLE IF NOT EXISTS expenses (
        id INTEGER PRIMARY KEY, amount REAL NOT NULL, category TEXT NOT NULL,
        description TEXT NOT NULL, spent_on TEXT NOT NULL)""")


@function_tool
def add_expense(amount: float, category: Category, description: str,
                spent_on: str | None = None) -> str:
    """Save one expense.

    Args:
        amount: Amount in Pakistani rupees.
        category: Best matching category. Meals and eating out are "food".
        description: Short description, e.g. "lunch".
        spent_on: Date as YYYY-MM-DD. Leave empty for today.
    """
    if amount <= 0:
        return "Not saved: amount must be greater than zero."
    try:
        day = date.fromisoformat(spent_on) if spent_on else date.today()
    except ValueError:
        return "Not saved: date must be YYYY-MM-DD."
    query("INSERT INTO expenses (amount, category, description, spent_on) VALUES (?,?,?,?)",
          (amount, category, description, day.isoformat()))
    return f"Saved Rs {amount:,.2f} ({category}: {description}) on {day}."


@function_tool
def get_spending(month: str | None = None, category: Category | None = None) -> dict:
    """Get the total, category breakdown (highest first) and individual expenses.

    Args:
        month: Month as YYYY-MM. Leave empty for the current month.
        category: Only this category. Leave empty for all.
    """
    month = month or date.today().strftime("%Y-%m")
    where, params = "WHERE substr(spent_on, 1, 7) = ?", [month]
    if category:
        where += " AND category = ?"
        params.append(category)
    by_category = query(f"SELECT category, SUM(amount) FROM expenses {where} "
                        "GROUP BY category ORDER BY SUM(amount) DESC", tuple(params))
    rows = query(f"SELECT spent_on, category, description, amount FROM expenses {where} "
                 "ORDER BY spent_on, id", tuple(params))
    return {"month": month, "total": sum(v for _, v in by_category),
            "by_category": dict(by_category), "expenses": rows}


def build_agent() -> Agent:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is missing. Add it to your .env file.")
    set_tracing_disabled(True)  # tracing would need an OpenAI key
    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

    return Agent(
        name="Expense Manager",
        instructions=(
            f"You are an expense management assistant. Today is {date.today()}. "
            "Currency is Pakistani rupees (Rs). Use add_expense to record spending "
            "and get_spending for every question about amounts. Never guess figures. "
            "'Food' questions cover both food and groceries: call get_spending "
            "without a category and add those two, showing each. "
            "A monthly report has the total, category breakdown with percentages, "
            "largest expenses and a short observation. Reply in plain text."),
        tools=[add_expense, get_spending],
        model=OpenAIChatCompletionsModel(
            model="gemini-3.6-flash", openai_client=client),
    )


async def main() -> None:
    init_db()
    agent = build_agent()
    session = SQLiteSession("chat")  # remembers this run's conversation
    print("Expense Manager ready. Type 'exit' to quit.")
    while True:
        text = input("You: ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        try:
            result = await Runner.run(agent, text, session=session)
            print(f"Agent: {result.final_output}\n")
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())