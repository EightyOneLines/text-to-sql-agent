"""
Text-to-SQL Analyst Agent (Gemini)
----------------------------------
A plain tool-calling loop (no framework):
  1. LLM sees the question + database schema (CREATE TABLE + sample rows)
  2. LLM calls the `run_sql` tool with a SELECT query
  3. We run it on a READ-ONLY connection and return rows or the error
  4. LLM reads the result, fixes the SQL if needed, or answers
  5. Repeat until done or MAX_STEPS is hit

Usage:
    df = pd.read_csv("sales.csv")
    load_csv_to_db(df, "data.db", "sales")
    agent = SQLAgent("data.db")
    answer, steps = agent.ask("Which region has the highest revenue?")
"""
import os
import re
import time
import sqlite3
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is not set in the .env file!")

# Check this name against Google's current model list
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_STEPS = 8            # hard stop so the agent can never loop forever
MAX_ROWS = 50            # row cap protects the context window
MAX_OUTPUT_CHARS = 4000  # truncate huge outputs
QUERY_TIMEOUT_S = 5      # abort slow queries

RUN_SQL = types.FunctionDeclaration(
    name="run_sql",
    description=(
        "Run a single read-only SQLite SELECT query against the database "
        "and return the resulting rows. Use only tables and columns that "
        "appear in the schema."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "query": types.Schema(type=types.Type.STRING, description="A single SQLite SELECT query")
        },
        required=["query"],
    ),
)


# ---- database helpers ---------------------------------------------------
def load_csv_to_db(df: pd.DataFrame, db_path: str = "data.db", table: str = "data") -> None:
    """Write a DataFrame into a SQLite table (done once, with a normal connection)."""
    conn = sqlite3.connect(db_path)
    try:
        df.to_sql(table, conn, if_exists="replace", index=False)
    finally:
        conn.close()


def open_readonly(db_path: str) -> sqlite3.Connection:
    """The real protection: a connection that cannot write, whatever SQL arrives."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def get_schema(db_path: str) -> str:
    conn = open_readonly(db_path)
    try:
        parts = []
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for name, ddl in tables:
            sample = conn.execute(f'SELECT * FROM "{name}" LIMIT 3').fetchall()
            parts.append(f"{ddl}\nSample rows: {sample}")
        return "\n\n".join(parts)
    finally:
        conn.close()


def build_system_prompt(schema: str) -> str:
    return f"""You are a careful data analyst who answers questions by writing SQLite queries.

Database schema:
{schema}

Rules:
- Always use the run_sql tool to get answers. Never guess numbers.
- Use only tables and columns that appear in the schema.
- Write a single read-only SELECT query. Never modify data.
- If a query returns an error, read the message, fix the SQL, and try again.
- Keep results small (use LIMIT, aggregates, ROUND).
- When done, give a short, clear answer in plain English with the key numbers.
- If the question cannot be answered from this schema, say so.
"""


class SQLAgent:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.client = genai.Client(api_key=API_KEY)
        self.config = types.GenerateContentConfig(
            system_instruction=build_system_prompt(get_schema(db_path)),
            tools=[types.Tool(function_declarations=[RUN_SQL])],
            # We run the loop ourselves so every step is visible and explainable
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.0,
        )
        self.contents = []  # conversation memory across questions

    # ---- tool: guarded SQL execution --------------------------------------
    def run_sql(self, query: str):
        """Returns (output_text, is_error)."""
        q = query.strip().rstrip(";").strip()

        # Defense in depth: SELECT/WITH only. The read-only connection is the real guard.
        if not re.match(r"(?is)^(select|with)\b", q):
            return "Only a single SELECT query is allowed.", True

        conn = None
        try:
            conn = open_readonly(self.db_path)
            deadline = time.time() + QUERY_TIMEOUT_S
            # returning non-zero from the handler aborts the running query
            conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)

            cur = conn.execute(q)  # sqlite3 rejects multiple statements here
            cols = [c[0] for c in cur.description]
            rows = cur.fetchmany(MAX_ROWS)

            out = f"columns: {cols}\n" + "\n".join(str(r) for r in rows)
            if len(rows) == MAX_ROWS:
                out += f"\n(showing first {MAX_ROWS} rows only)"
            if not rows:
                out += "\n(no rows returned)"
            return out[:MAX_OUTPUT_CHARS], False
        except Exception as e:
            return f"SQL error: {e}", True
        finally:
            if conn is not None:
                conn.close()

    # ---- LLM call with a simple retry (free tier has rate limits) ---------
    def _generate(self):
        for attempt in range(3):
            try:
                return self.client.models.generate_content(
                    model=MODEL_NAME, contents=self.contents, config=self.config
                )
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))

    # ---- the agent loop ----------------------------------------------------
    def ask(self, question: str):
        """Returns (final_answer, steps). Each step is a dict for the UI.

        Step keys: step, code (the SQL), output, images (always empty), is_error.
        The keys match the old pandas agent, so an existing Streamlit UI still works.
        """
        self.contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=question)])
        )
        steps = []

        for step_num in range(1, MAX_STEPS + 1):
            resp = self._generate()

            if not resp.candidates or resp.candidates[0].content is None:
                return "The model returned an empty response. Please rephrase.", steps

            self.contents.append(resp.candidates[0].content)
            calls = resp.function_calls  # None / [] if the model just answered

            # No tool call -> the model is giving its final answer
            if not calls:
                return resp.text or "(no answer returned)", steps

            # Run every tool call and send the results back
            response_parts = []
            for call in calls:
                query = (call.args or {}).get("query", "")
                output, is_error = self.run_sql(query)
                steps.append(
                    {
                        "step": step_num,
                        "code": query,
                        "output": output,
                        "images": [],
                        "is_error": is_error,
                    }
                )
                # Gemini convention: "output" key on success, "error" key on failure
                payload = {"error": output} if is_error else {"output": output}
                response_parts.append(
                    types.Part.from_function_response(name=call.name, response=payload)
                )
            self.contents.append(types.Content(role="user", parts=response_parts))

        return (
            "I hit my step limit before finishing. Try a more specific question.",
            steps,
        )