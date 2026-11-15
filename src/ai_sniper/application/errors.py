"""Application-layer errors."""


class UnknownMethodError(KeyError):
    """A detection method name was requested that is not registered."""

    def __init__(self, name: str) -> None:
        super().__init__(f"unknown detection method: {name}")
        self.name = name
