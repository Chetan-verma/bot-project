"""
Unit Tests for the AI Chatbot project.

Covers:
  1. Calculator tool
  2. RAG retriever (text cleaning)
  3. Database layer (ChatDatabase)
  4. Retry logic
  5. Orchestrator (mocked LLM)
  6. FastAPI endpoints

Run:
    pytest tests/test_unit.py -v
"""

import os
import sys
import time
import uuid
import sqlite3
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

# Ensure project root is on the path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)


# ═════════════════════════════════════════════════════════
#  1. CALCULATOR TESTS
# ═════════════════════════════════════════════════════════
from tools.calculator import Calculator


class TestCalculator:
    """Test the Calculator tool."""

    def setup_method(self):
        self.calc = Calculator()

    def test_basic_addition(self):
        assert self.calc.calculate("2 + 3") == "5"

    def test_basic_subtraction(self):
        assert self.calc.calculate("10 - 4") == "6"

    def test_multiplication(self):
        assert self.calc.calculate("6 * 7") == "42"

    def test_division(self):
        assert self.calc.calculate("20 / 4") == "5.0"

    def test_complex_expression(self):
        result = self.calc.calculate("(25 * 4) + 10 / 2")
        assert result == "105.0"

    def test_sqrt(self):
        assert self.calc.calculate("sqrt(144)") == "12.0"

    def test_sin_pi_half(self):
        result = float(self.calc.calculate("sin(pi / 2)"))
        assert abs(result - 1.0) < 1e-10

    def test_power(self):
        assert self.calc.calculate("pow(2, 10)") == "1024"

    def test_factorial(self):
        assert self.calc.calculate("factorial(5)") == "120"

    def test_division_by_zero(self):
        result = self.calc.calculate("10 / 0")
        assert "Error" in result
        assert "division by zero" in result.lower()

    def test_invalid_expression(self):
        result = self.calc.calculate("foo bar")
        assert "Error" in result

    def test_empty_expression(self):
        result = self.calc.calculate("")
        assert "Error" in result

    def test_negative_sqrt(self):
        result = self.calc.calculate("sqrt(-1)")
        assert "Error" in result

    def test_constants(self):
        pi_val = float(self.calc.calculate("pi"))
        assert abs(pi_val - 3.14159) < 0.001

        e_val = float(self.calc.calculate("e"))
        assert abs(e_val - 2.71828) < 0.001


# ═════════════════════════════════════════════════════════
#  2. RAG RETRIEVER CLEANING TESTS
# ═════════════════════════════════════════════════════════
from tools.rag import RAGRetriever


class TestRAGCleaning:
    """Test the _clean_chunk static method."""

    def test_strip_section_numbers(self):
        text = "1.1.1 Introduction to transformers"
        result = RAGRetriever._clean_chunk(text)
        assert result == "Introduction to transformers"

    def test_strip_bracketed_markers(self):
        text = "[Chapter 7] This is the content"
        result = RAGRetriever._clean_chunk(text)
        assert result == "This is the content"

    def test_strip_email_address(self):
        text = "Some content with user@example.com in it"
        result = RAGRetriever._clean_chunk(text)
        assert "user@example.com" not in result
        assert "Some content with" in result

    def test_strip_your_email_address_marker(self):
        text = "[your email address] LLMs are a type of AI"
        result = RAGRetriever._clean_chunk(text)
        assert "[your email address]" not in result
        assert "LLMs are a type of AI" in result

    def test_strip_ip_address(self):
        text = "192.168.1.1\nActual content here"
        result = RAGRetriever._clean_chunk(text)
        assert "192.168.1.1" not in result
        assert "Actual content here" in result

    def test_strip_url(self):
        text = "https://example.com/path\nContent below"
        result = RAGRetriever._clean_chunk(text)
        assert "https://example.com" not in result

    def test_strip_page_numbers(self):
        text = "Page 42\nActual content"
        result = RAGRetriever._clean_chunk(text)
        assert "Page 42" not in result

    def test_strip_licensed_to(self):
        text = "Licensed to John Doe\nTransformers are models"
        result = RAGRetriever._clean_chunk(text)
        assert "Licensed" not in result
        assert "Transformers are models" in result

    def test_strip_manning_meap(self):
        text = "Manning Publications MEAP\nContent here"
        result = RAGRetriever._clean_chunk(text)
        assert "Manning" not in result

    def test_collapse_blank_lines(self):
        text = "Line 1\n\n\n\n\nLine 2"
        result = RAGRetriever._clean_chunk(text)
        assert "\n\n\n" not in result
        assert "Line 1" in result
        assert "Line 2" in result

    def test_empty_after_cleaning(self):
        text = "[Chapter 1]"
        result = RAGRetriever._clean_chunk(text)
        assert result == ""

    def test_no_cleaning_needed(self):
        text = "This is clean text with no artifacts."
        result = RAGRetriever._clean_chunk(text)
        assert result == text


# ═════════════════════════════════════════════════════════
#  3. DATABASE TESTS
# ═════════════════════════════════════════════════════════
from database.sql_lit import ChatDatabase


class TestChatDatabase:
    """Test database operations using isolated temp DB per test."""

    def setup_method(self):
        """Create a unique temp DB with the expected schema for each test."""
        uid = uuid.uuid4().hex[:8]
        self.db_path = os.path.join(PROJECT_ROOT, f"test_chat_{uid}.db")
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                thread_id TEXT,
                checkpoint_ns TEXT,
                checkpoint_id TEXT,
                parent_checkpoint_id TEXT,
                type TEXT,
                checkpoint BLOB,
                metadata BLOB
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS writes (
                thread_id TEXT,
                checkpoint_ns TEXT,
                checkpoint_id TEXT,
                task_id TEXT,
                idx INTEGER,
                channel TEXT,
                type TEXT,
                value BLOB
            )
        """)
        self.conn.commit()
        self._db_instance = None

    def teardown_method(self):
        """Close all connections and clean up the temp DB."""
        self.conn.close()
        # Also close the ChatDatabase connection if one was created
        if self._db_instance is not None:
            try:
                self._db_instance._conn.close()
            except Exception:
                pass
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except PermissionError:
                pass  # best-effort on Windows

    def _get_db(self):
        """Get a ChatDatabase instance and track it for teardown."""
        db = ChatDatabase(self.db_path)
        self._db_instance = db
        return db

    def _insert_session(self, thread_id: str):
        """Insert dummy data for a session."""
        self.conn.execute(
            "INSERT INTO checkpoints VALUES (?, '', 'cp1', NULL, 'test', '', '')",
            (thread_id,),
        )
        self.conn.execute(
            "INSERT INTO writes VALUES (?, '', 'cp1', 'task1', 0, 'messages', 'test', '')",
            (thread_id,),
        )
        self.conn.commit()

    def test_list_empty(self):
        db = self._get_db()
        assert db.list_session_ids() == []

    def test_list_sessions(self):
        self._insert_session("session-1")
        self._insert_session("session-2")
        db = self._get_db()
        ids = db.list_session_ids()
        assert set(ids) == {"session-1", "session-2"}

    def test_list_unique_ids(self):
        """Duplicate thread_ids should only appear once."""
        self._insert_session("dup-session")
        self._insert_session("dup-session")
        db = self._get_db()
        ids = db.list_session_ids()
        assert ids.count("dup-session") == 1

    def test_delete_session(self):
        self._insert_session("del-me")
        db = self._get_db()
        assert "del-me" in db.list_session_ids()

        result = db.delete_session("del-me")
        assert result is True
        assert "del-me" not in db.list_session_ids()

        # Verify writes are also deleted
        count = self.conn.execute(
            "SELECT COUNT(*) FROM writes WHERE thread_id = 'del-me'"
        ).fetchone()[0]
        assert count == 0

    def test_delete_nonexistent_session(self):
        db = self._get_db()
        # Should not raise, just return True (0 rows deleted is fine)
        result = db.delete_session("does-not-exist")
        assert result is True

    def test_checkpointer_property(self):
        db = self._get_db()
        cp = db.checkpointer
        assert cp is not None

    # --- token usage tests ---

    def test_insert_and_get_token_usage(self):
        db = self._get_db()
        db.create_session("tok-sess")
        db.insert_token_usage("tok-sess", input_tokens=100, output_tokens=50,
                              total_tokens=150, model="llama-3.1-8b", node="agent")
        db.insert_token_usage("tok-sess", input_tokens=200, output_tokens=80,
                              total_tokens=280, model="llama-3.1-8b", node="agent")

        stats = db.get_session_token_stats("tok-sess")
        assert stats["total_input"] == 300
        assert stats["total_output"] == 130
        assert stats["total_tokens"] == 430
        assert stats["llm_calls"] == 2

    def test_token_stats_empty_session(self):
        db = self._get_db()
        stats = db.get_session_token_stats("nonexistent")
        assert stats["total_tokens"] == 0
        assert stats["llm_calls"] == 0

    # --- trace tests ---

    def test_insert_and_get_traces(self):
        db = self._get_db()
        db.create_session("trace-sess")
        db.insert_trace("trace-sess", user_message="hello",
                        ai_response="hi there",
                        trace_data=[{"node": "agent", "has_response": True}],
                        duration_ms=350)

        traces = db.get_session_traces("trace-sess")
        assert len(traces) == 1
        assert traces[0]["user_message"] == "hello"
        assert traces[0]["ai_response"] == "hi there"
        assert traces[0]["duration_ms"] == 350
        assert isinstance(traces[0]["trace_data"], list)
        assert traces[0]["trace_data"][0]["node"] == "agent"

    def test_traces_empty_session(self):
        db = self._get_db()
        traces = db.get_session_traces("nonexistent")
        assert traces == []

    # --- delete cascade tests ---

    def test_delete_cleans_token_and_trace(self):
        db = self._get_db()
        db.create_session("del-all")
        db.insert_token_usage("del-all", input_tokens=10, output_tokens=5, total_tokens=15)
        db.insert_trace("del-all", user_message="q", ai_response="a",
                        trace_data=[], duration_ms=100)

        db.delete_session("del-all")

        stats = db.get_session_token_stats("del-all")
        assert stats["llm_calls"] == 0
        traces = db.get_session_traces("del-all")
        assert traces == []


# ═════════════════════════════════════════════════════════
#  4. RETRY LOGIC TESTS
# ═════════════════════════════════════════════════════════
from agent.orchestrator import _retry


class TestRetryLogic:
    """Test the _retry helper function."""

    def test_success_first_try(self):
        """Should return immediately on success."""
        result = _retry(lambda: 42, retries=3, label="test")
        assert result == 42

    def test_success_after_retries(self):
        """Should succeed after transient failures."""
        call_count = {"n": 0}

        def flaky():
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise ConnectionError("flaky")
            return "ok"

        result = _retry(flaky, retries=3, delay=0.01, label="flaky")
        assert result == "ok"
        assert call_count["n"] == 3

    def test_fail_all_retries(self):
        """Should raise the last error after all retries fail."""
        def always_fail():
            raise ValueError("always fails")

        with pytest.raises(ValueError, match="always fails"):
            _retry(always_fail, retries=2, delay=0.01, label="fail")

    def test_retry_count(self):
        """Should call the function exactly retries times."""
        call_count = {"n": 0}

        def fail():
            call_count["n"] += 1
            raise RuntimeError("fail")

        with pytest.raises(RuntimeError):
            _retry(fail, retries=3, delay=0.01, label="count")
        assert call_count["n"] == 3

    def test_retry_with_logger(self):
        """Should log warnings on retries."""
        logger = MagicMock()

        def fail_once():
            if not hasattr(fail_once, "called"):
                fail_once.called = True
                raise ConnectionError("network error")
            return "ok"

        result = _retry(fail_once, retries=3, delay=0.01,
                         label="logged", logger=logger)
        assert result == "ok"
        logger.warning.assert_called_once()

    def test_exponential_backoff_timing(self):
        """Delays should increase exponentially."""
        call_times = []

        def fail_then_ok():
            call_times.append(time.time())
            if len(call_times) < 3:
                raise RuntimeError("fail")
            return "ok"

        _retry(fail_then_ok, retries=3, delay=0.1, label="timing")

        # Check delays: second gap should be ~2x the first
        gap1 = call_times[1] - call_times[0]
        gap2 = call_times[2] - call_times[1]
        assert gap1 >= 0.08   # ~0.1s with some tolerance
        assert gap2 >= 0.15   # ~0.2s with some tolerance


# ═════════════════════════════════════════════════════════
#  5. ORCHESTRATOR TESTS (mocked LLM)
# ═════════════════════════════════════════════════════════


class TestOrchestratorRouting:
    """Test the _should_continue routing logic."""

    def test_route_to_tools(self):
        """Should route to tools when tool_calls are present."""
        from agent.orchestrator import ChatOrchestrator

        mock_msg = MagicMock()
        mock_msg.tool_calls = [{"name": "calculator", "args": {"expression": "2+2"}}]

        state = {"messages": [mock_msg]}

        # Create instance with mocked dependencies
        with patch.object(ChatOrchestrator, "__init__", lambda self: None):
            orch = ChatOrchestrator()
            orch.SUMMARIZE_THRESHOLD = 10
            orch._logger = MagicMock()
            result = orch._should_continue(state)
            assert result == "tools"

    def test_route_to_summarize(self):
        """Should route to summarize when too many messages."""
        from agent.orchestrator import ChatOrchestrator

        mock_msg = MagicMock()
        mock_msg.tool_calls = []

        state = {"messages": [mock_msg] * 15}

        with patch.object(ChatOrchestrator, "__init__", lambda self: None):
            orch = ChatOrchestrator()
            orch.SUMMARIZE_THRESHOLD = 10
            orch._logger = MagicMock()
            result = orch._should_continue(state)
            assert result == "summarize"

    def test_route_to_end(self):
        """Should route to __end__ when messages are within threshold."""
        from agent.orchestrator import ChatOrchestrator

        mock_msg = MagicMock()
        mock_msg.tool_calls = []

        state = {"messages": [mock_msg] * 5}

        with patch.object(ChatOrchestrator, "__init__", lambda self: None):
            orch = ChatOrchestrator()
            orch.SUMMARIZE_THRESHOLD = 10
            orch._logger = MagicMock()
            result = orch._should_continue(state)
            assert result == "__end__"

    def test_route_tools_priority_over_summarize(self):
        """Tool calls should take priority even with many messages."""
        from agent.orchestrator import ChatOrchestrator

        mock_msg = MagicMock()
        mock_msg.tool_calls = [{"name": "rag_search"}]

        state = {"messages": [mock_msg] * 15}

        with patch.object(ChatOrchestrator, "__init__", lambda self: None):
            orch = ChatOrchestrator()
            orch.SUMMARIZE_THRESHOLD = 10
            orch._logger = MagicMock()
            result = orch._should_continue(state)
            assert result == "tools"


# ═════════════════════════════════════════════════════════
#  6. FASTAPI ENDPOINT TESTS
# ═════════════════════════════════════════════════════════


class TestFastAPIEndpoints:
    """Test API endpoints using TestClient."""

    @pytest.fixture(autouse=True)
    def setup_client(self):
        """Set up FastAPI TestClient with mocked orchestrator."""
        # Mock the orchestrator before importing the app
        with patch("app.ChatOrchestrator") as MockOrch:
            mock_bot = MagicMock()
            MockOrch.return_value = mock_bot

            # Mock get_history to return empty by default
            mock_bot.get_history.return_value = []
            mock_bot.chat_with_trace.return_value = {
                "response": "Hello!",
                "trace": [{"node": "agent", "has_response": True}],
                "token_usage": [{"input_tokens": 50, "output_tokens": 20,
                                 "total_tokens": 70, "model": "llama-3.1-8b",
                                 "node": "agent", "duration_s": 0.5}],
                "duration_ms": 500,
            }

            from fastapi.testclient import TestClient
            from app import app

            # Set the global bot
            import app as app_module
            app_module.bot = mock_bot

            self.client = TestClient(app)
            self.mock_bot = mock_bot
            yield

    def test_health(self):
        resp = self.client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    def test_create_session(self):
        resp = self.client.post("/session/create")
        assert resp.status_code == 200
        data = resp.json()
        assert "session_id" in data
        assert len(data["session_id"]) == 36  # UUID format

    def test_chat_success(self):
        resp = self.client.post("/chat", json={
            "session_id": "test-session",
            "message": "Hello!",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["ai_response"] == "Hello!"
        assert data["session_id"] == "test-session"
        assert "trace" in data
        assert len(data["trace"]) > 0

    def test_chat_empty_message(self):
        resp = self.client.post("/chat", json={
            "session_id": "test-session",
            "message": "   ",
        })
        assert resp.status_code == 400

    def test_get_session_empty(self):
        # Mock get_state to return proper string values for Pydantic
        mock_state = MagicMock()
        mock_state.values = {"summary": ""}
        self.mock_bot._app.get_state.return_value = mock_state
        resp = self.client.get("/session/test-session")
        assert resp.status_code == 200
        data = resp.json()
        assert data["messages"] == []

    def test_delete_session_not_found(self):
        self.mock_bot.get_history.return_value = []
        resp = self.client.delete("/session/nonexistent")
        assert resp.status_code == 404

    def test_list_sessions(self):
        with patch("app.get_all_session_ids", return_value=["s1", "s2"]):
            self.mock_bot.get_history.return_value = []
            self.mock_bot._app.get_state.return_value = MagicMock(
                values={"summary": ""}
            )
            resp = self.client.get("/sessions")
            assert resp.status_code == 200
            data = resp.json()
            assert "sessions" in data


# ═════════════════════════════════════════════════════════
#  7. STATE TESTS
# ═════════════════════════════════════════════════════════
from state.state import ChatState


class TestChatState:
    """Test the ChatState TypedDict."""

    def test_state_has_messages(self):
        assert "messages" in ChatState.__annotations__

    def test_state_has_summary(self):
        assert "summary" in ChatState.__annotations__


# ═════════════════════════════════════════════════════════
#  8. PROMPT TESTS
# ═════════════════════════════════════════════════════════
from Instructions.prompt import SYSTEM_PROMPT


class TestPrompt:
    """Test the system prompt template."""

    def test_prompt_has_placeholder(self):
        assert "{chat_summary}" in SYSTEM_PROMPT

    def test_prompt_formats_correctly(self):
        result = SYSTEM_PROMPT.format(chat_summary="Test summary")
        assert "Test summary" in result
        assert "{chat_summary}" not in result

    def test_prompt_has_tool_instructions(self):
        assert "rag_search" in SYSTEM_PROMPT
        assert "calculator" in SYSTEM_PROMPT

    def test_prompt_has_quality_rules(self):
        assert "concise" in SYSTEM_PROMPT.lower()

    def test_prompt_no_citation_rule(self):
        assert "cite" in SYSTEM_PROMPT.lower() or "citation" in SYSTEM_PROMPT.lower()


# ═════════════════════════════════════════════════════════
#  Run directly
# ═════════════════════════════════════════════════════════
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
