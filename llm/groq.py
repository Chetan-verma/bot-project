"""
Groq LLM wrapper — keeps all the LLM setup in one place.
"""

import os
import logging

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
log = logging.getLogger(__name__)


class GroqLLM:
    """Thin wrapper around ChatGroq so we don't repeat config everywhere."""

    def __init__(self, model_name="llama-3.1-8b-instant", temperature=0, max_tokens=2048):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not found — add it to .env")

        try:
            self._model = ChatGroq(
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                groq_api_key=api_key,
            )
            log.info("LLM ready (model=%s)", model_name)
        except Exception as e:
            log.error("Couldn't init Groq: %s", e)
            raise

    @property
    def model(self):
        return self._model

    def bind_tools(self, tools):
        """Bind tools to the model for function-calling."""
        try:
            return self._model.bind_tools(tools)
        except Exception as e:
            log.error("Tool binding failed: %s", e)
            raise
