"""Streamlit chat UI for the Procurement Assistant (SPEC section 6.2).

Run from the repo root:  streamlit run app/streamlit_app.py

This file only draws the page. Running the agent lives in `procurement_agent/chat.py`.
Configuration comes from environment variables only (locally loaded from `.env` by
`procurement_agent/db.py`); this file never reads `.env` or `st.secrets`.
"""

import sys
from pathlib import Path

import streamlit as st

# `streamlit run app/streamlit_app.py` puts the app/ folder on the path, not the repo root,
# so add the root to make `import procurement_agent` work.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Each example must make sense on its own (no "the cheapest one" or "that product"), so the
# buttons can be clicked in any order. Example 4 names Quillfern's only corrugated box
# (PKG-001) because "that product" would be ambiguous when several suppliers sell one.
EXAMPLE_QUESTIONS = [
    "Which suppliers in Pune sell corrugated boxes?",
    "Which ISO 9001 certified packaging suppliers deliver to Chennai within 5 days?",
    "What are the return and payment terms of Quillfern Packaging?",
    "How much would 5,000 units of Quillfern Packaging's corrugated box (PKG-001) cost, "
    "and how much do I save compared with the list price?",
]

ABOUT_TEXT = (
    "**About this demo**  \n"
    "All data is made-up sample data (no real companies). It runs on free tiers: the Gemini "
    "API, Neo4j AuraDB Free and Streamlit Community Cloud, so answers can be slow and the "
    "free limits can run out. Purchase orders are drafts and are never sent."
)

st.set_page_config(page_title="Procurement Assistant", page_icon="📦")


def load_chat_module():
    """Import the chat backend module, or show a friendly error and stop the page.

    The import loads the agent, which needs the environment variables (for example
    GEMINI_MODEL). The error message names a missing variable but never shows a value.
    """
    try:
        from procurement_agent import chat
        return chat
    except Exception as exc:  # noqa: BLE001 - show a message, not a stack trace
        st.error("The app is not configured correctly, so it cannot start.")
        if isinstance(exc, RuntimeError):
            st.caption(str(exc))
        st.stop()


chat = load_chat_module()


@st.cache_resource
def get_backend():
    """Create the agent backend once and share it between all browser sessions."""
    return chat.AgentBackend()


def start_new_chat() -> None:
    """Clear the history, reset the question counter and start a fresh ADK session."""
    backend = get_backend()
    old_session = st.session_state.get("session_id")
    if old_session:
        backend.delete_session(old_session)
    st.session_state.session_id = backend.new_session()
    st.session_state.messages = []
    st.session_state.question_count = 0


def queue_question(question: str) -> None:
    """Button callback: remember which example was clicked; it is answered on the re-run."""
    st.session_state.pending = question


def show_turn(turn) -> None:
    """Draw one answer: the text (or a warning) and the "How I answered" panel."""
    if turn.kind == chat.KIND_ANSWER:
        st.markdown(turn.answer)
    else:
        st.warning(turn.answer)
    with st.expander("How I answered"):
        if not turn.tool_calls:
            st.write("No tools were called.")
        for number, call in enumerate(turn.tool_calls, start=1):
            st.markdown(f"**{number}. `{call.name}`**")
            st.caption("Inputs")
            st.json(call.args or {}, expanded=True)
            st.caption("Result")
            if call.result is None:
                st.write("No result was returned.")
            else:
                st.json(call.result, expanded=False)
        st.markdown("**Sources stated in the answer:** " + (turn.sources or "none"))


# ------------------------------------------------------------------ session setup

if "session_id" not in st.session_state:
    try:
        start_new_chat()
    except Exception:  # noqa: BLE001 - show a message, not a stack trace
        st.error("The agent could not be started. Check the configuration and try again.")
        st.stop()

limit_reached = st.session_state.question_count >= chat.MAX_QUESTIONS_PER_SESSION

# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.header("Procurement Assistant")
    st.markdown(ABOUT_TEXT)
    st.divider()
    st.subheader("Try an example")
    for index, example in enumerate(EXAMPLE_QUESTIONS):
        st.button(example, key=f"example_{index}", on_click=queue_question, args=(example,),
                  disabled=limit_reached, width="stretch")
    st.divider()
    st.button("New chat", on_click=start_new_chat, width="stretch")
    st.caption(f"Questions used: {st.session_state.question_count} of "
               f"{chat.MAX_QUESTIONS_PER_SESSION}")

# ------------------------------------------------------------------ chat

st.title("📦 Procurement Assistant")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["text"])
        else:
            show_turn(message["turn"])

typed = st.chat_input("Ask about suppliers, prices or policies",
                      disabled=limit_reached)
clicked_example = st.session_state.pop("pending", None)
question = typed or clicked_example

if limit_reached:
    st.info(chat.LIMIT_REACHED_MESSAGE)
elif question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Working on it (the free tier keeps a pause between steps)..."):
            # Check the database first: if it is down (for example a paused Aura Free
            # instance), the question is not sent to Gemini and does not count.
            if get_backend().database_is_reachable():
                st.session_state.question_count += 1
                turn = get_backend().ask(st.session_state.session_id, question)
            else:
                turn = chat.Turn(chat.KIND_DATABASE_DOWN, chat.DATABASE_DOWN_MESSAGE)
        show_turn(turn)
    st.session_state.messages.append({"role": "assistant", "turn": turn})
    st.rerun()  # refresh the sidebar counter and the disabled state of the input
