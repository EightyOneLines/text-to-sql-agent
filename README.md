# Text-to-SQL Analyst Agent

Ask questions about a CSV in plain English. An LLM agent writes SQL, runs it on a read-only database, fixes its own errors, and answers. Every generated query is shown so you can verify it.

Built with Python, Gemini function calling, SQLite and Streamlit. The agent loop is written by hand, with no agent framework.

![demo](screenshot.png)

## How it works

```
question -> LLM sees schema + sample rows
         -> calls run_sql(query)
         -> we run it on a READ-ONLY connection
         -> rows or error go back to the LLM
         -> LLM fixes the SQL or gives the final answer
         -> repeat until done or MAX_STEPS
```

- The model never runs anything itself. It requests a tool call, and our code executes it and returns the result.
- If a query fails, the error message is returned to the model, which rewrites the SQL and retries.
- Conversation history is kept, so follow-up questions work.

## Safety design

| Guard | What it does |
|---|---|
| Read-only connection (`mode=ro`) | The database cannot be modified, whatever SQL is sent. This is the real protection. |
| SELECT/WITH check | Rejects anything that is not a read query before it runs. |
| Single statement | SQLite rejects multiple statements in one call. |
| Row cap (50) | Keeps results small and protects the context window. |
| Query timeout (5s) | Aborts slow or runaway queries. |
| Step limit (8) | The agent cannot loop forever or burn API credits. |

## Project structure

```
agent.py          agent loop, SQL tool, schema builder
app.py            Streamlit UI
requirements.txt
```

## Run it

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) and create a `.env` file next to `agent.py`:
   ```
   GEMINI_API_KEY=your_key_here
   ```
   Optional: set `GEMINI_MODEL` to use a different model name.
3. Start the app:
   ```
   streamlit run app.py
   ```
4. Upload a CSV in the sidebar and ask a question, for example:
   - How many rows are there?
   - Which category has the highest total?
   - What is the average value per month?

## Design decisions

- **No framework.** The loop is about 40 lines, so every step is visible and explainable.
- **SQL instead of generated Python.** Running model-written Python with `exec()` gives it full access to the machine. SQL on a read-only connection removes that risk.
- **Schema plus sample rows in the prompt.** The model sees real column names and value formats, which cuts down wrong column guesses.
- **Show the generated SQL.** Users can check the query instead of trusting the answer.

## Limitations

- The data lives in one SQLite table loaded from a CSV.
- Large schemas would not fit in the prompt, so relevant tables would need to be retrieved first.
- Generated SQL can still be wrong. There is no automated accuracy evaluation yet, and one could be built from questions with known answers.
- Conversation history grows without limit and would need trimming or summarising in long sessions.
