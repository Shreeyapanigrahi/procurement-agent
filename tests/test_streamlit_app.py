"""Offline tests of the Streamlit page using Streamlit's AppTest. NO Gemini, NO Neo4j.

The real agent backend is replaced by a fake one that returns prepared answers, so these
tests check only the page: examples, "How I answered" panel, "New chat", the 10-question
limit and the friendly messages.
"""

import tomllib
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from procurement_agent import chat

APP_FILE = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


class FakeBackend:
    """Stands in for `chat.AgentBackend`: no model, no database."""

    next_turn: chat.Turn
    asked: list[str]
    deleted: list[str]
    counter = 0
    database_up = True

    def __init__(self) -> None:
        pass

    def database_is_reachable(self) -> bool:
        return FakeBackend.database_up

    def new_session(self) -> str:
        FakeBackend.counter += 1
        return f"session-{FakeBackend.counter}"

    def delete_session(self, session_id: str) -> None:
        FakeBackend.deleted.append(session_id)

    def ask(self, session_id: str, question: str) -> chat.Turn:
        FakeBackend.asked.append(question)
        return FakeBackend.next_turn


def _good_turn() -> chat.Turn:
    call = chat.ToolCall("find_suppliers", {"located_in_city": "Pune"},
                         {"matching_suppliers": ["Quillfern Packaging"]})
    return chat.Turn(chat.KIND_ANSWER, "Quillfern Packaging.\nSources: Quillfern (graph)",
                     [call], "Quillfern (graph)")


@pytest.fixture
def app(monkeypatch) -> AppTest:
    """A started page with the fake backend. Clears Streamlit's resource cache first."""
    st.cache_resource.clear()
    FakeBackend.asked, FakeBackend.deleted, FakeBackend.counter = [], [], 0
    FakeBackend.database_up = True
    FakeBackend.next_turn = _good_turn()
    monkeypatch.setattr(chat, "AgentBackend", FakeBackend)
    return AppTest.from_file(APP_FILE, default_timeout=30).run()


def _ask(app: AppTest, question: str) -> AppTest:
    """Type a question into the chat box and run the page."""
    app.chat_input[0].set_value(question)
    return app.run()


def test_page_starts_with_four_examples_new_chat_and_about_note(app: AppTest) -> None:
    """The page starts without errors and has every control from SPEC 6.2."""
    assert not app.exception
    assert len(app.chat_input) == 1
    example_buttons = [b for b in app.button if b.key and b.key.startswith("example_")]
    assert len(example_buttons) == 4
    assert any(b.label == "New chat" for b in app.button)
    assert any("About this demo" in m.value and "sample data" in m.value for m in app.sidebar.markdown)


def test_answer_shows_text_and_how_i_answered_panel(app: AppTest) -> None:
    """After a question: the answer, the panel with the tool name, and the sources."""
    _ask(app, "Which suppliers in Pune sell corrugated boxes?")
    assert not app.exception
    assert FakeBackend.asked == ["Which suppliers in Pune sell corrugated boxes?"]
    assert any("Quillfern Packaging" in m.value for m in app.chat_message[1].markdown)
    assert [e.label for e in app.expander] == ["How I answered"]
    panel_text = " ".join(m.value for m in app.expander[0].markdown)
    assert "find_suppliers" in panel_text
    assert "Quillfern (graph)" in panel_text
    assert len(app.expander[0].json) == 2  # inputs and result


def test_clicking_an_example_asks_that_question(app: AppTest) -> None:
    """An example button sends its exact text to the agent."""
    app.button(key="example_0").click().run()
    assert not app.exception
    assert FakeBackend.asked == ["Which suppliers in Pune sell corrugated boxes?"]
    assert len(app.chat_message) == 2


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_every_example_works_on_its_own_in_a_fresh_chat(app: AppTest, index: int) -> None:
    """Clicking any example first (out of order) sends exactly that example's text."""
    label = app.button(key=f"example_{index}").label
    app.button(key=f"example_{index}").click().run()
    assert not app.exception
    assert FakeBackend.asked == [label]


def test_examples_do_not_depend_on_earlier_answers(app: AppTest) -> None:
    """No example may use words that need an earlier answer; example 4 names its product."""
    labels = [app.button(key=f"example_{i}").label for i in range(4)]
    context_words = ["that product", "the cheapest", "that one", "that supplier", "for that"]
    for label in labels:
        assert not any(word in label.lower() for word in context_words), label
    assert "Quillfern Packaging" in labels[2]
    assert "Quillfern Packaging" in labels[3] and "PKG-001" in labels[3]


def test_example_four_sku_belongs_to_quillfern_in_the_sample_data() -> None:
    """PKG-001 in the example text must really be Quillfern's corrugated box."""
    products = Path(APP_FILE).parent.parent / "data" / "output" / "products.csv"
    if not products.exists():
        pytest.skip("sample data not generated (run python data/generate.py)")
    rows = [line.split(",") for line in products.read_text(encoding="utf-8").splitlines()]
    row = next(r for r in rows if r[0] == "PKG-001")
    assert row[1].startswith("Corrugated Box") and row[3] == "Quillfern Packaging"


@pytest.mark.parametrize("kind, text", [
    (chat.KIND_RATE_LIMIT, "The free Gemini rate limit was reached."),
    (chat.KIND_BUSY, "The model is busy, please try again in a moment."),
    (chat.KIND_DATABASE_DOWN, chat.DATABASE_DOWN_MESSAGE),
    (chat.KIND_ERROR, chat.GENERIC_ERROR_MESSAGE),
])
def test_problems_are_shown_as_a_warning_not_a_crash(app: AppTest, kind: str, text: str) -> None:
    """Rate limit, busy model, database down and other errors show a warning box."""
    FakeBackend.next_turn = chat.Turn(kind, text)
    _ask(app, "anything")
    assert not app.exception
    assert [w.value for w in app.warning] == [text]


def test_database_down_question_is_not_sent_and_not_counted(app: AppTest) -> None:
    """A paused database: friendly warning, the agent is never asked (0 Gemini requests),
    and the question does not use up one of the 10."""
    FakeBackend.database_up = False
    _ask(app, "Which suppliers in Pune sell corrugated boxes?")
    assert not app.exception
    assert FakeBackend.asked == []
    assert [w.value for w in app.warning] == [chat.DATABASE_DOWN_MESSAGE]
    assert app.session_state["question_count"] == 0

    FakeBackend.database_up = True  # database resumed: the next question works and counts
    _ask(app, "Which suppliers in Pune sell corrugated boxes?")
    assert FakeBackend.asked == ["Which suppliers in Pune sell corrugated boxes?"]
    assert app.session_state["question_count"] == 1


def test_streamlit_config_hides_error_details_from_visitors() -> None:
    """The repo-root config hides stack traces from public visitors (logs keep them)."""
    config_file = Path(APP_FILE).parent.parent / ".streamlit" / "config.toml"
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert config["client"]["showErrorDetails"] == "none"


def test_limit_of_ten_questions_then_polite_message_and_new_chat_resets(app: AppTest) -> None:
    """Question 10 is answered, then the input is disabled; New chat starts again."""
    for number in range(chat.MAX_QUESTIONS_PER_SESSION):
        assert app.chat_input[0].disabled is False
        _ask(app, f"question {number}")
    assert len(FakeBackend.asked) == chat.MAX_QUESTIONS_PER_SESSION
    assert app.chat_input[0].disabled is True
    assert all(b.disabled for b in app.button if b.key and b.key.startswith("example_"))
    assert [i.value for i in app.info] == [chat.LIMIT_REACHED_MESSAGE]
    assert not app.exception

    first_session = app.session_state["session_id"]
    next(b for b in app.button if b.label == "New chat").click().run()
    assert app.chat_input[0].disabled is False
    assert app.session_state["question_count"] == 0
    assert len(app.chat_message) == 0
    assert app.session_state["session_id"] != first_session
    assert FakeBackend.deleted == [first_session]


def test_new_chat_clears_the_history(app: AppTest) -> None:
    """New chat removes the messages and counts from zero."""
    _ask(app, "hello")
    assert len(app.chat_message) == 2
    next(b for b in app.button if b.label == "New chat").click().run()
    assert len(app.chat_message) == 0
    assert app.session_state["question_count"] == 0


def test_backend_that_cannot_start_shows_friendly_error(monkeypatch) -> None:
    """If the agent cannot be created, the page shows a message instead of a stack trace."""
    class BrokenBackend(FakeBackend):
        def new_session(self) -> str:
            raise RuntimeError("boom with internal detail")

    st.cache_resource.clear()
    monkeypatch.setattr(chat, "AgentBackend", BrokenBackend)
    page = AppTest.from_file(APP_FILE, default_timeout=30).run()
    assert not page.exception
    assert len(page.error) == 1
    assert "internal detail" not in page.error[0].value
