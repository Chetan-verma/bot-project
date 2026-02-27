"""
Orchestrator — LangGraph chatbot class that routes to RAG and Calculator tools.

Usage:
    from agent.orchestrator import ChatOrchestrator

    bot = ChatOrchestrator()
    bot.run()   # interactive REPL

    # or programmatic
    response = bot.chat("What is attention?", thread_id="1")
"""

import sys
import time
import logging
from pathlib import Path
from typing import Literal, Callable, Any

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from llm.groq import GroqLLM
from state.state import ChatState
from tools.calculator import Calculator
from tools.rag import RAGRetriever
from database.sql_lit import get_checkpointer
from Instructions.prompt import SYSTEM_PROMPT


# ─────────────────────────────────────────────────────────
#  Tool definitions (module-level so ToolNode can pick them up)
# ─────────────────────────────────────────────────────────
_calculator = Calculator()
_rag = RAGRetriever()

_tool_logger = logging.getLogger("orchestrator.tools")


def _retry(fn: Callable, *, max_retries: int = 3, base_delay: float = 1.0,
           label: str = "call", logger: logging.Logger | None = None) -> Any:
    """
    Retry a callable with exponential backoff.

    Parameters
    ----------
    fn          : zero-arg callable to execute
    max_retries : how many times to retry on failure
    base_delay  : initial delay in seconds (doubles each retry)
    label       : name shown in log messages
    logger      : logger instance (optional)
    """
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                delay = base_delay * (2 ** (attempt - 1))  # 1s, 2s, 4s
                if logger:
                    logger.warning(
                        "⚠️ RETRY %d/%d for %s (%.1fs delay): %s",
                        attempt, max_retries, label, delay, str(e)[:100]
                    )
                time.sleep(delay)
            else:
                if logger:
                    logger.error("❌ FAILED after %d retries for %s: %s",
                                 max_retries, label, str(e)[:150])
    raise last_err


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input: a math expression like '(25 * 4) + sqrt(144)'."""
    return _retry(
        lambda: _calculator.calculate(expression),
        max_retries=2, label="calculator", logger=_tool_logger,
    )


@tool
def rag_search(query: str) -> str:
    """Search the knowledge base for relevant information.

    Input: a natural language question or topic.
    Returns: raw text excerpts from the knowledge base.

    IMPORTANT: The returned text is raw source material. You MUST read it,
    extract the relevant parts, and answer the user's question in your own
    words. Never copy-paste the raw output to the user.
    """
    return _retry(
        lambda: _rag.retrieve(query),
        max_retries=2, label="rag_search", logger=_tool_logger,
    )


# ─────────────────────────────────────────────────────────
#  Orchestrator class
# ─────────────────────────────────────────────────────────
class ChatOrchestrator:
    """
    LangGraph-based chatbot orchestrator.

    Hybrid memory strategy
    ──────────────────────
    • **Sliding window**  – the last WINDOW_SIZE messages are always kept
      in full so the LLM has recent context.
    • **Running summary**  – when total messages exceed SUMMARIZE_THRESHOLD,
      the oldest messages (those outside the window) are summarized and
      removed.  The summary is injected into the system prompt.
    • If the history is still short, no summarisation happens at all
      (no wasted LLM call).

    Graph:
      START → agent → tools        (if tool calls)
              agent → summarize → END  (if window overflows)
              agent → END              (if window is OK)
    """

    TOOLS = [calculator, rag_search]

    # Sliding window: how many recent messages to keep in full
    WINDOW_SIZE = 6
    # Only trigger summarisation when total messages exceed this
    SUMMARIZE_THRESHOLD = 10

    def __init__(self) -> None:
        self._logger = logging.getLogger("orchestrator")
        self._logger.setLevel(logging.INFO)
        # Add a console handler if none exists
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter(
                "%(asctime)s │ %(message)s", datefmt="%H:%M:%S"
            ))
            self._logger.addHandler(handler)

        groq = GroqLLM()
        self._llm = groq.model
        self._llm_with_tools = groq.bind_tools(self.TOOLS)
        self._checkpointer = get_checkpointer()
        self._app = self._build_graph()

    # ── Graph construction ───────────────────────────────
    def _build_graph(self):
        graph = StateGraph(ChatState)

        graph.add_node("agent", self._agent_node)
        graph.add_node("tools", ToolNode(self.TOOLS))
        graph.add_node("summarize", self._summarize_node)

        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", self._should_continue)
        graph.add_edge("tools", "agent")
        graph.add_edge("summarize", END)

        return graph.compile(checkpointer=self._checkpointer)

    # ── Nodes ────────────────────────────────────────────
    def _agent_node(self, state: ChatState):
        """Invoke the LLM with system prompt + tools."""
        self._logger.info("🧠 NODE: agent  │  messages=%d", len(state["messages"]))
        summary = state.get("summary", "")

        system_msg = SystemMessage(content=SYSTEM_PROMPT.format(
            chat_summary=summary if summary else "No previous history.",
        ))

        msgs = [system_msg] + state["messages"]

        t0 = time.time()
        response = _retry(
            lambda: self._llm_with_tools.invoke(msgs),
            max_retries=3, base_delay=1.0,
            label="LLM (agent)", logger=self._logger,
        )
        elapsed = time.time() - t0

        # Log tool calls if any
        if hasattr(response, "tool_calls") and response.tool_calls:
            tool_names = [tc["name"] for tc in response.tool_calls]
            self._logger.info("🔧 TOOLS REQUESTED: %s  (%.2fs)", ", ".join(tool_names), elapsed)
        else:
            self._logger.info("💬 RESPONSE READY  (%.2fs)", elapsed)

        return {"messages": [response]}

    def _summarize_node(self, state: ChatState):
        """Summarise old messages outside the sliding window, then trim them."""
        messages = state["messages"]
        self._logger.info("📝 NODE: summarize  │  evicting %d msgs, keeping %d",
                          len(messages) - self.WINDOW_SIZE, self.WINDOW_SIZE)
        summary = state.get("summary", "")

        # ── 1. Split: messages to evict vs. messages to keep ──
        keep_start = len(messages) - self.WINDOW_SIZE
        to_evict = messages[:keep_start]

        # ── 2. Build the summarisation prompt (only evicted msgs) ──
        if summary:
            prompt = (
                f"Existing conversation summary:\n{summary}\n\n"
                "The messages above are being removed from the active window. "
                "Update the summary to incorporate them. "
                "Return ONLY the updated summary in 2-4 concise sentences."
            )
        else:
            prompt = (
                "The messages above are being removed from the active window. "
                "Create a concise summary capturing the key points. "
                "Return ONLY the summary in 2-4 sentences."
            )

        t0 = time.time()
        summarize_msgs = to_evict + [HumanMessage(content=prompt)]
        response = _retry(
            lambda: self._llm.invoke(summarize_msgs),
            max_retries=3, base_delay=1.0,
            label="LLM (summarize)", logger=self._logger,
        )
        new_summary = response.content
        elapsed = time.time() - t0
        self._logger.info("📝 SUMMARY UPDATED  (%.2fs)", elapsed)

        # ── 3. Remove the evicted messages from state ─────────
        delete_msgs = [RemoveMessage(id=m.id) for m in to_evict]

        return {"summary": new_summary, "messages": delete_msgs}

    # ── Routing ──────────────────────────────────────────
    def _should_continue(
        self, state: ChatState
    ) -> Literal["tools", "summarize", "__end__"]:
        """
        Three-way routing after the agent node:
          • tool_calls present  → go to 'tools'
          • too many messages   → go to 'summarize' (trim + summarise)
          • otherwise           → go straight to END (no extra LLM call)
        """
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            self._logger.info("🔀 ROUTE: agent → tools")
            return "tools"
        if len(state["messages"]) > self.SUMMARIZE_THRESHOLD:
            self._logger.info("🔀 ROUTE: agent → summarize  (messages=%d > threshold=%d)",
                              len(state["messages"]), self.SUMMARIZE_THRESHOLD)
            return "summarize"
        self._logger.info("🔀 ROUTE: agent → END")
        return "__end__"

    # ── Public API ───────────────────────────────────────
    def chat(self, message: str, thread_id: str = "default") -> str:
        """
        Send a message and return the AI response.

        Parameters
        ----------
        message   : user's input text
        thread_id : conversation thread (for multi-turn memory)
        """
        result = self.chat_with_trace(message, thread_id)
        return result["response"]

    def chat_with_trace(self, message: str, thread_id: str = "default") -> dict:
        """
        Send a message and return the AI response + execution trace.

        Returns
        -------
        dict with keys:
          response : str          — the AI's text reply
          trace    : list[dict]   — execution trace (node, detail, time)
        """
        config = {"configurable": {"thread_id": thread_id}}
        inputs = {"messages": [("user", message)]}
        trace: list[dict] = []
        response = ""

        self._logger.info("━" * 50)
        self._logger.info("▶ START  │  thread=%s  │  msg=%s", thread_id, message[:60])
        total_t0 = time.time()

        try:
            for update in self._app.stream(inputs, config=config, stream_mode="updates"):
                for node_name, node_output in update.items():
                    step = {"node": node_name, "time": time.time()}

                    if node_name == "agent":
                        msgs = node_output.get("messages", [])
                        if msgs:
                            last_msg = msgs[-1]
                            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                                tools_used = [tc["name"] for tc in last_msg.tool_calls]
                                step["tools_requested"] = tools_used
                            else:
                                response = last_msg.content or ""
                                step["has_response"] = True

                    elif node_name == "tools":
                        msgs = node_output.get("messages", [])
                        tool_results = []
                        for m in msgs:
                            name = getattr(m, "name", "unknown")
                            content = (m.content or "")[:100]
                            tool_results.append({"tool": name, "result_preview": content})
                            self._logger.info("🔧 TOOL RESULT: %s → %s…", name, content[:60])
                        step["tool_results"] = tool_results

                    elif node_name == "summarize":
                        step["action"] = "trimmed_old_messages"
                        new_summary = node_output.get("summary", "")
                        step["summary_preview"] = new_summary[:100]

                    trace.append(step)

            total_elapsed = time.time() - total_t0
            self._logger.info("✅ DONE  │  %.2fs total  │  %d steps", total_elapsed, len(trace))
            self._logger.info("━" * 50)

            # Detect Groq license / auth errors returned as content
            if response and "Licensed for" in response:
                response = (
                    "⚠️ API Error: Your Groq API key appears to be invalid or expired. "
                    "Please generate a new key at https://console.groq.com/keys "
                    "and update your .env file."
                )

        except Exception as e:
            error_msg = str(e)
            self._logger.error("❌ ERROR: %s", error_msg)
            if "auth" in error_msg.lower() or "api key" in error_msg.lower() or "401" in error_msg:
                response = (
                    "⚠️ Authentication Error: Your Groq API key is invalid. "
                    "Please generate a new key at https://console.groq.com/keys "
                    "and update your .env file."
                )
            else:
                response = f"⚠️ Error: {error_msg}"
            trace.append({"node": "error", "detail": error_msg})

        return {"response": response, "trace": trace}

    def stream(self, message: str, thread_id: str = "default"):
        """Stream the response — yields each chunk for real-time output."""
        config = {"configurable": {"thread_id": thread_id}}
        inputs = {"messages": [("user", message)]}

        for chunk in self._app.stream(inputs, config=config, stream_mode="values"):
            yield chunk

    def get_history(self, session_id: str) -> list:
        """Retrieve past messages for a session from the checkpointer."""
        config = {"configurable": {"thread_id": session_id}}
        state = self._app.get_state(config)
        if state and state.values:
            return state.values.get("messages", [])
        return []

    def run(self, session_id: str | None = None) -> None:
        """Interactive REPL loop with session persistence."""

        if not session_id:
            session_id = input("🔑  Enter session ID (or press Enter for 'default'): ").strip()
            if not session_id:
                session_id = "default"

        # Check if this session has history
        history = self.get_history(session_id)
        if history:
            print(f"\n♻️  Resuming session '{session_id}' ({len(history)} messages found)")
            print("   Last messages:")
            for msg in history[-4:]:  # show last 4 messages
                role = msg.type.upper()
                content = msg.content[:100] if msg.content else "(tool call)"
                print(f"   [{role}] {content}")
        else:
            print(f"\n🆕  Starting new session '{session_id}'")

        print("\n🤖  Chatbot Ready!  Type your message below.")
        print("    Type 'quit' to exit.\n")

        while True:
            try:
                user_input = input("👤  You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye! 👋")
                break

            if not user_input:
                continue
            if user_input.lower() in {"quit", "exit", "q"}:
                print(f"Session '{session_id}' saved. Goodbye! 👋")
                break

            print()
            for chunk in self.stream(user_input, thread_id=session_id):
                chunk["messages"][-1].pretty_print()
            print()


# ─────────────────────────────────────────────────────────
#  Direct execution
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    bot = ChatOrchestrator()
    bot.run()

