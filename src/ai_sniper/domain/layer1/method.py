"""The interface each detection method implements: text in, score out."""

from abc import ABC, abstractmethod


class DetectionMethod(ABC):
    """A detection method of a layer."""

    @abstractmethod
    def inspect(self, text: str) -> float:
        """Return the method's raw score for ``text``."""
