"""Layer 3 infrastructure: local Ollama judge + external ZeroGPT API detector."""

from .ollama_judge import (
    LlmJudgeError,
    LlmJudgeInspector,
    LlmJudgeResponseError,
    LlmJudgeUnavailableError,
    VotingJudgeInspector,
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
    "VotingJudgeInspector",
    "ZeroGptClient",
    "ZeroGptError",
    "ZeroGptInspector",
    "ZeroGptResponseError",
    "ZeroGptTextTooLongError",
    "ZeroGptUnavailableError",
]
