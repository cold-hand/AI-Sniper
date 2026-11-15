"""Ollama-backed infrastructure: HTTP client and the language-model adapter."""

from .client import SCORING_OPTIONS, OllamaClient, OllamaError
from .language_model import OllamaLanguageModel

__all__ = ["OllamaClient", "OllamaError", "OllamaLanguageModel", "SCORING_OPTIONS"]
