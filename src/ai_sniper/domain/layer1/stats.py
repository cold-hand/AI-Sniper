"""Value objects shared by layer-1 methods and the language-model port."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenObservation:
    """A model's statistics for one next-token position of a text.

    Position i describes the distribution the model places *before* token i.
    ``ranked`` is the top-k support as (token_id, log_prob) pairs sorted by
    descending log-prob; ``actual_logprob`` is the log-prob of the token that
    actually occurs next when it falls inside that support (``None`` otherwise);
    ``tail_floor`` is the log-prob of the lowest-ranked candidate, the standard
    bound used when the actual token is unseen.
    """

    ranked: tuple[tuple[int, float], ...]
    next_token_id: int
    actual_logprob: float | None
    tail_floor: float
