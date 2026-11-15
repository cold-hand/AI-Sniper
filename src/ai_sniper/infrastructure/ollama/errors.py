"""Ollama errors."""

from __future__ import annotations


class OllamaError(RuntimeError):
    """The Ollama service could not serve a scoring request."""
