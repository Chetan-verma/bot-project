"""
LangGraph State — defines the shared state for the chatbot graph.

Usage:
    from state.state import ChatState

    # LangGraph will manage this state automatically across nodes.
"""

from __future__ import annotations

from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    """
    Shared state passed between all nodes in the LangGraph graph.

    Attributes
    ----------
    messages : list[BaseMessage]
        Full conversation history (human, ai, tool messages).
        Uses the `add_messages` reducer so new messages are appended
        automatically — you never overwrite the whole list.

    summary : str
        Running summary of older conversation history.
        Used to keep context when the message list is trimmed
        to stay within the LLM's token window.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    summary: str
