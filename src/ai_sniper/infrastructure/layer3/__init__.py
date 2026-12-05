"""Layer 3 infrastructure: local Ollama judge + external ZeroGPT API detector."""

from .ollama_judge import (
    LlmJudgeError,
    LlmJudgeInspector,
    LlmJudgeResponseError,
    LlmJudgeUnavailableError,
)
from .zerogpt import (
    ZeroGptClient,
    ZeroGptError,
    ZeroGptInspector,
    ZeroGptResponseError,
    ZeroGptTextTooLongError,
    ZeroGptUnavailableError,
)

__all__ = [
    "LlmJudgeError",
    "LlmJudgeInspector",
    "LlmJudgeResponseError",
    "LlmJudgeUnavailableError",
    "ZeroGptClient",
    "ZeroGptError",
    "ZeroGptInspector",
    "ZeroGptResponseError",
    "ZeroGptTextTooLongError",
    "ZeroGptUnavailableError",
]
