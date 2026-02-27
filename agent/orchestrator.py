"""
LangGraph chatbot orchestrator.

Wires up the LLM, tools (calculator + RAG), and a hybrid memory
strategy (sliding window + running summary). Exposes a simple
.chat() / .chat_with_trace() API.
"""

import sys
import time
import logging
from pathlib import Path
from typing import Literal, Callable, Any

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

log = logging.getLogger("orchestrator")


# -- retry helper --

def _retry(fn: Callable, *, retries=3, delay=1.0, label="call", logger=None) -> Any:
    """Simple exponential backoff: delay doubles each attempt."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if attempt < retries:
                wait = delay * (2 ** (attempt - 1))
                if logger:
                    logger.warning("retry %d/%d for %s (%.1fs): %s",
                                   attempt, retries, label, wait, str(e)[:100])
                time.sleep(wait)
            elif logger:
                logger.error("gave up after %d retries for %s: %s",
                             retries, label, str(e)[:150])
    raise last_err


# -- tool definitions --

_calc = Calculator()
_rag = RAGRetriever()
_tlog = logging.getLogger("orchestrator.tools")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression like '(25 * 4) + sqrt(144)'."""
    return _retry(lambda: _calc.calculate(expression),
                  retries=2, label="calculator", logger=_tlog)


@tool
def rag_search(query: str) -> str:
    """Search the knowledge base for relevant info. You MUST synthesize
    the returned text and answer in your own words."""
    return _retry(lambda: _rag.retrieve(query),
                  retries=2, label="rag_search", logger=_tlog)


# -- main orchestrator class --

class ChatOrchestrator:
    """
    Hybrid memory chatbot:
    - Keeps last WINDOW_SIZE messages in full (sliding window)
    - Summarizes older messages when count > SUMMARIZE_THRESHOLD
    - Graph: START -> agent -> tools (loop) / summarize -> END
    """

    TOOLS = [calculator, rag_search]
    WINDOW_SIZE = 6
    SUMMARIZE_THRESHOLD = 10

    def __init__(self):
        self._logger = log
        self._logger.setLevel(logging.INFO)
        if not self._logger.handlers:
            h = logging.StreamHandler()
            h.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
            self._logger.addHandler(h)

        try:
            groq = GroqLLM()
            self._llm = groq.model
            self._llm_with_tools = groq.bind_tools(self.TOOLS)
            self._checkpointer = get_checkpointer()
            self._app = self._build_graph()
            self._logger.info("orchestrator ready")
        except Exception as e:
            self._logger.error("init failed: %s", e)
            raise

    def _build_graph(self):
        g = StateGraph(ChatState)
        g.add_node("agent", self._agent_node)
        g.add_node("tools", ToolNode(self.TOOLS))
        g.add_node("summarize", self._summarize_node)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", self._should_continue)
        g.add_edge("tools", "agent")
        g.add_edge("summarize", END)
        return g.compile(checkpointer=self._checkpointer)

    # -- graph nodes --

    def _agent_node(self, state: ChatState):
        self._logger.info("node:agent | msgs=%d", len(state["messages"]))
        summary = state.get("summary", "") or "No previous history."
        sys_msg = SystemMessage(content=SYSTEM_PROMPT.format(chat_summary=summary))

        t0 = time.time()
        resp = _retry(lambda: self._llm_with_tools.invoke([sys_msg] + state["messages"]),
                      retries=3, delay=1.0, label="LLM", logger=self._logger)
        dt = time.time() - t0

        # pull token usage from response metadata
        token_info = {}
        usage = getattr(resp, "usage_metadata", None)
        if usage:
            token_info = {
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            }
        resp_meta = getattr(resp, "response_metadata", {}) or {}
        token_info["model"] = resp_meta.get("model_name", "")
        token_info["node"] = "agent"
        token_info["duration_s"] = round(dt, 3)

        # stash on the response so we can grab it during streaming
        resp._token_info = token_info

        if hasattr(resp, "tool_calls") and resp.tool_calls:
            names = [tc["name"] for tc in resp.tool_calls]
            self._logger.info("tools requested: %s (%.2fs, %d tokens)",
                              ", ".join(names), dt, token_info.get("total_tokens", 0))
        else:
            self._logger.info("response ready (%.2fs, %d tokens)",
                              dt, token_info.get("total_tokens", 0))

        return {"messages": [resp]}

    def _summarize_node(self, state: ChatState):
        msgs = state["messages"]
        split = len(msgs) - self.WINDOW_SIZE
        to_evict = msgs[:split]

        self._logger.info("node:summarize | evicting %d, keeping %d",
                          len(to_evict), self.WINDOW_SIZE)

        old_summary = state.get("summary", "")
        if old_summary:
            prompt = (f"Current summary:\n{old_summary}\n\n"
                      "Update it with the messages above. 2-4 sentences only.")
        else:
            prompt = "Summarize the messages above in 2-4 concise sentences."

        t0 = time.time()
        try:
            resp = _retry(lambda: self._llm.invoke(to_evict + [HumanMessage(content=prompt)]),
                          retries=3, delay=1.0, label="summarize", logger=self._logger)
            new_summary = resp.content

            # capture token usage for the summarize call too
            usage = getattr(resp, "usage_metadata", None)
            if usage:
                resp._token_info = {
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                    "model": (getattr(resp, "response_metadata", {}) or {}).get("model_name", ""),
                    "node": "summarize",
                    "duration_s": round(time.time() - t0, 3),
                }
        except Exception as e:
            self._logger.error("summarize failed, keeping old summary: %s", e)
            new_summary = old_summary

        self._logger.info("summary updated (%.2fs)", time.time() - t0)
        delete = [RemoveMessage(id=m.id) for m in to_evict]
        return {"summary": new_summary, "messages": delete}

    # -- routing --

    def _should_continue(self, state: ChatState) -> Literal["tools", "summarize", "__end__"]:
        last = state["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            self._logger.info("route: agent -> tools")
            return "tools"
        if len(state["messages"]) > self.SUMMARIZE_THRESHOLD:
            self._logger.info("route: agent -> summarize (%d msgs)", len(state["messages"]))
            return "summarize"
        self._logger.info("route: agent -> end")
        return "__end__"

    # -- public api --

    def chat(self, message, thread_id="default"):
        """Send a message, get back just the text response."""
        return self.chat_with_trace(message, thread_id)["response"]

    def chat_with_trace(self, message, thread_id="default"):
        """Send a message, get back {response, trace, token_usage}."""
        config = {"configurable": {"thread_id": thread_id}}
        trace = []
        token_usage_list = []
        response = ""

        self._logger.info("=" * 40)
        self._logger.info("start | thread=%s | %s", thread_id, message[:60])
        t0 = time.time()

        try:
            for update in self._app.stream({"messages": [("user", message)]},
                                           config=config, stream_mode="updates"):
                for node, output in update.items():
                    step = {"node": node, "time": time.time()}

                    if node == "agent":
                        agent_msgs = output.get("messages", [])
                        if agent_msgs:
                            last = agent_msgs[-1]
                            # grab token info stashed by _agent_node
                            tinfo = getattr(last, "_token_info", None)
                            if tinfo:
                                token_usage_list.append(tinfo)
                                step["token_usage"] = tinfo

                            if hasattr(last, "tool_calls") and last.tool_calls:
                                step["tools_requested"] = [tc["name"] for tc in last.tool_calls]
                            else:
                                response = last.content or ""
                                step["has_response"] = True

                    elif node == "tools":
                        results = []
                        for m in output.get("messages", []):
                            name = getattr(m, "name", "unknown")
                            preview = (m.content or "")[:100]
                            results.append({"tool": name, "result_preview": preview})
                            self._logger.info("tool result: %s -> %s...", name, preview[:60])
                        step["tool_results"] = results

                    elif node == "summarize":
                        step["action"] = "trimmed_old_messages"
                        step["summary_preview"] = output.get("summary", "")[:100]

                    trace.append(step)

            duration_ms = int((time.time() - t0) * 1000)
            self._logger.info("done | %.2fs | %d steps | %d LLM calls",
                              time.time() - t0, len(trace), len(token_usage_list))

            # catch groq license weirdness
            if response and "Licensed for" in response:
                response = ("API error — your Groq key seems invalid. "
                            "Get a new one at https://console.groq.com/keys")

        except Exception as e:
            err = str(e)
            self._logger.error("error: %s", err)
            duration_ms = int((time.time() - t0) * 1000)
            if "auth" in err.lower() or "api key" in err.lower():
                response = ("Auth error — invalid Groq key. "
                            "Get a new one at https://console.groq.com/keys")
            else:
                response = f"Error: {err}"
            trace.append({"node": "error", "detail": err})

        return {
            "response": response,
            "trace": trace,
            "token_usage": token_usage_list,
            "duration_ms": duration_ms,
        }

    def get_history(self, session_id):
        """Pull messages for a session from the checkpoint."""
        try:
            state = self._app.get_state({"configurable": {"thread_id": session_id}})
            if state and state.values:
                return state.values.get("messages", [])
        except Exception as e:
            self._logger.error("get_history failed for %s: %s", session_id, e)
        return []

    def run(self, session_id=None):
        """Interactive REPL for quick testing."""
        if not session_id:
            session_id = input("Session ID (enter for 'default'): ").strip() or "default"

        history = self.get_history(session_id)
        if history:
            print(f"\nResuming '{session_id}' ({len(history)} messages)")
        else:
            print(f"\nNew session '{session_id}'")

        print("Type 'quit' to exit.\n")

        while True:
            try:
                msg = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            if not msg:
                continue
            if msg.lower() in ("quit", "exit", "q"):
                print(f"Session '{session_id}' saved. Bye!")
                break

            result = self.chat_with_trace(msg, thread_id=session_id)
            print(f"\nBot: {result['response']}\n")


if __name__ == "__main__":
    ChatOrchestrator().run()
