"""In-memory implementation of the application MethodRegistry port."""

from ai_sniper.application import UnknownMethodError
from ai_sniper.domain.layer1 import DetectionMethod


class InMemoryMethodRegistry:
    """Simple insertion-ordered registry used by the composition root."""

    def __init__(self, methods: list[tuple[str, DetectionMethod]], default_name: str) -> None:
        self._methods: dict[str, DetectionMethod] = {}
        self._order: list[str] = []
        for name, method in methods:
            if name in self._methods:
                raise ValueError(f"duplicate method name: {name}")
            self._methods[name] = method
            self._order.append(name)
        self._default = default_name

    def get(self, name: str) -> DetectionMethod:
        try:
            return self._methods[name]
        except KeyError:
            raise UnknownMethodError(name) from None

    def names(self) -> list[str]:
        return list(self._order)

    def default_name(self) -> str:
        return self._default
