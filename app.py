import pandas as pd
import streamlit as st

from agent import SQLAgent, load_csv_to_db

DB_PATH = "data.db"
TABLE = "data"

st.set_page_config(page_title="Text-to-SQL Analyst", layout="wide")
st.title("Text-to-SQL Analyst Agent")

# ---- sidebar: upload a CSV and build the agent -----------------------------
uploaded = st.sidebar.file_uploader("Upload a CSV", type="csv")

if uploaded is not None:
    # rebuild only when a different file is uploaded
    if st.session_state.get("file_name") != uploaded.name:
        df = pd.read_csv(uploaded)
        load_csv_to_db(df, DB_PATH, TABLE)
        st.session_state.agent = SQLAgent(DB_PATH)
        st.session_state.file_name = uploaded.name
        st.session_state.history = []
        st.session_state.preview = df.head()

    st.sidebar.success(f"Loaded {uploaded.name} as table `{TABLE}`")
    st.sidebar.dataframe(st.session_state.preview)
else:
    st.info("Upload a CSV in the sidebar to start.")
    st.stop()

# ---- replay the conversation -----------------------------------------------
for item in st.session_state.history:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        if item["steps"]:
            with st.expander(f"Show {len(item['steps'])} SQL step(s)"):
                for s in item["steps"]:
                    st.code(s["code"], language="sql")
                    if s["is_error"]:
                        st.error(s["output"])
                    else:
                        st.text(s["output"])

# ---- new question ------------------------------------------------------------
question = st.chat_input("Ask a question about your data")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, steps = st.session_state.agent.ask(question)
        st.write(answer)
        if steps:
            with st.expander(f"Show {len(steps)} SQL step(s)"):
                for s in steps:
                    st.code(s["code"], language="sql")
                    if s["is_error"]:
                        st.error(s["output"])
                    else:
                        st.text(s["output"])
    st.session_state.history.append(
        {"question": question, "answer": answer, "steps": steps}
    )