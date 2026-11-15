"""LanguageModelPort implementation on top of Ollama.

Scoring strategy ("incremental pass"): to obtain per-position statistics for
an existing text we run one generation request per position, where the
prompt is the decoded token prefix and exactly one token is generated with
requested logprobs. Positions whose decoded prefix would merge differently
under the tokenizer (boundary artifact) are skipped so the prompt tokenises
back to exactly the original prefix.
"""

from __future__ import annotations

from ai_sniper.domain.layer1 import InsufficientTextError, LanguageModelPort, TokenObservation

from .client import OllamaClient


class OllamaLanguageModel(LanguageModelPort):
    """Statistical view over one model served by Ollama."""

    def __init__(
        self,
        client: OllamaClient,
        tokenizer,
        model_name: str,
        top_logprobs: int = 20,
        max_token_observed: int = 512,
    ) -> None:
        self._client = client
        self._tokenizer = tokenizer
        self._model_name = model_name
        self._top_logprobs = top_logprobs
        self._max_token_observed = max_token_observed

    def next_token_stats(self, text: str) -> list[TokenObservation]:
        token_ids = self._tokenizer.encode(text)
        if len(token_ids) < 2:
            raise InsufficientTextError(
                f"text must contain at least 2 tokens for layer-1 scoring (got {len(token_ids)})"
            )
        token_ids = token_ids[: self._max_token_observed]
        stats: list[TokenObservation] = []
        for position in range(1, len(token_ids)):
            prefix = self._tokenizer.decode_prefix(token_ids, position)
            if not self._prefix_is_stable(prefix, token_ids[:position]):
                continue
            response = self._client.generate_raw(self._model_name, prompt=prefix, top_logprobs=self._top_logprobs)
            observation = self._observation_from(response, next_token_id=token_ids[position])
            if observation is not None:
                stats.append(observation)
        return stats

    def _prefix_is_stable(self, prefix: str, expected_ids: list[int]) -> bool:
        try:
            return self._tokenizer.encode(prefix) == expected_ids
        except (KeyError, ValueError):
            return False

    def _observation_from(self, response: dict, *, next_token_id: int) -> TokenObservation | None:
        logprobs = response.get("logprobs") or []
        if not logprobs:
            return None
        entry = logprobs[0]
        candidates = entry.get("top_logprobs") or []
        if not candidates:
            return None
        tail_floor = candidates[-1]["logprob"]
        ranked: list[tuple[int, float]] = []
        for candidate in candidates:
            token_id = self._tokenizer.id_for_bytes(bytes(candidate["bytes"]))
            if token_id is not None:
                ranked.append((token_id, candidate["logprob"]))
        ranked.sort(key=lambda item: item[1], reverse=True)
        actual_logprob = next(
            (logprob for token_id, logprob in ranked if token_id == next_token_id),
            None,
        )
        return TokenObservation(
            ranked=tuple(ranked),
            next_token_id=next_token_id,
            actual_logprob=actual_logprob,
            tail_floor=tail_floor,
        )
