"""Ports the application layer owns; infrastructure implements them.

These follow the architecture guideline: 'Application layer... Defines
interfaces (ports) that the Infrastructure layer must implement'.
"""

from typing import Protocol

from ai_sniper.domain.layer1 import DetectionMethod


class MethodRegistry(Protocol):
    """Registry of available detection methods."""

    def get(self, name: str) -> DetectionMethod:
        """Resolve a method by registry name (raises UnknownMethodError)."""

    def names(self) -> list[str]:
        """Registered method names in stable order."""

    def default_name(self) -> str:
        """Name of the default method."""
