"""
Groq LLM wrapper — centralises LLM initialisation.

Usage:
    from llm.groq import GroqLLM

    llm = GroqLLM()
    response = llm.model.invoke("Hello!")
    llm_with_tools = llm.bind_tools([my_tool])
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


class GroqLLM:
    """
    Wrapper around ChatGroq for easy reuse across the project.

    Provides:
      • model          — the raw ChatGroq instance
      • bind_tools()   — returns a new instance with tools bound
    """

    def __init__(
        self,
        model_name: str = "llama-3.1-8b-instant",
        temperature: float = 0,
        max_tokens: int = 2048,
    ) -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not found. Add it to your .env file."
            )

        self._model = ChatGroq(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            groq_api_key=api_key,
        )

    @property
    def model(self) -> ChatGroq:
        """Return the raw ChatGroq instance."""
        return self._model

    def bind_tools(self, tools: list):
        """Return a new LLM instance with tools bound."""
        return self._model.bind_tools(tools)
