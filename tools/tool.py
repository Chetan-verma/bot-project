"""
Tool Registry — central place to register, discover, and execute tools.

The orchestrator only needs to import this file:

    from tools.tool import ToolRegistry

    registry = ToolRegistry()
    available = registry.get_tool_descriptions()   # for the LLM system prompt
    result = registry.execute("calculator", "25 * 4")
    result = registry.execute("rag_search", "What is attention?")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from calculator import Calculator
from rag import RAGRetriever

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
#  Tool definition
# ─────────────────────────────────────────────────────────
@dataclass
class Tool:
    """Metadata + callable for a single tool."""
    name: str
    description: str
    func: Callable[[str], str]


# ─────────────────────────────────────────────────────────
#  Registry
# ─────────────────────────────────────────────────────────
class ToolRegistry:
    """
    Manages all available tools.

    Provides:
      • get_tool_descriptions() — formatted list for LLM system prompts
      • execute(tool_name, query) — run a tool by name
      • get_tool(tool_name) — get a Tool object directly
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

        # Auto-register built-in tools
        self._register_defaults()

    # ── Registration ─────────────────────────────────────
    def register(self, name: str, description: str, func: Callable[[str], str]) -> None:
        """Register a new tool."""
        self._tools[name] = Tool(name=name, description=description, func=func)
        logger.info("Registered tool: %s", name)

    def _register_defaults(self) -> None:
        """Register all built-in tools."""
        calc = Calculator()
        self.register(
            name="calculator",
            description="Evaluate mathematical expressions. Input: a math expression string (e.g. '(25 * 4) + sqrt(144)').",
            func=calc.calculate,
        )

        rag = RAGRetriever()
        self.register(
            name="rag_search",
            description="Search the knowledge base for relevant information. Input: a natural language query.",
            func=rag.retrieve,
        )

    # ── Lookup & Execution ───────────────────────────────
    def execute(self, tool_name: str, query: str) -> str:
        """Execute a tool by name and return the result string."""
        tool = self._tools.get(tool_name)
        if tool is None:
            available = ", ".join(self._tools.keys())
            return f"Error: unknown tool '{tool_name}'. Available: {available}"

        logger.info("Executing tool '%s' with query: %s", tool_name, query[:100])
        return tool.func(query)

    def get_tool(self, tool_name: str) -> Tool | None:
        """Get a Tool object by name."""
        return self._tools.get(tool_name)

    def get_tool_names(self) -> list[str]:
        """Return list of all registered tool names."""
        return list(self._tools.keys())

    def get_tool_descriptions(self) -> str:
        """
        Return a formatted string describing all tools —
        ready to paste into an LLM system prompt.
        """
        lines = []
        for tool in self._tools.values():
            lines.append(f"- {tool.name}: {tool.description}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────
#  Quick test
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    registry = ToolRegistry()

    print("\n📋  Available tools:\n")
    print(registry.get_tool_descriptions())

    print("\n\n🧮  Calculator test:")
    print(" ", registry.execute("calculator", "sqrt(144) + 10 * 2"))

    print("\n🔍  RAG test:")
    print(" ", registry.execute("rag_search", "What is a transformer?"))
