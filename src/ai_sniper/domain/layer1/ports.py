"""Domain port for statistical views over a served language model.

Infrastructure implements this port (e.g. an Ollama-backed adapter); domain
methods depend only on the abstraction.
"""

from abc import ABC, abstractmethod

from .stats import TokenObservation


class LanguageModelPort(ABC):
    """Statistics of a language model over a text.

    Implementations return one observation per scored position
    (position i = the distribution before token i, i in 1..L-1).
    """

    @abstractmethod
    def next_token_stats(self, text: str) -> list[TokenObservation]:
        """Per-position statistics for ``text``."""
