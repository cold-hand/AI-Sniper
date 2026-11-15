"""LanguageModelPort implementation on HuggingFace transformers.

Strategy ("single-pass"): one ``torch.no_grad()`` forward pass per model over
the (truncated) token ids yields exact full-vocabulary logits; a float32
``log_softmax`` turns them into per-position next-token log-probabilities.
Positions map 1:1 to the local tokenization - no re-tokenization round trips,
no support-skip heuristics.

Fidelity notes versus the Ollama adapter:
- ``actual_logprob`` is always the exact log-prob of the real next token
  (full vocabulary is available), never a support-based estimate.
- ``ranked`` is the top-``top_k`` support (default 1000, far deeper than
  Ollama's provider cap of 20) and ``tail_floor`` is the log-prob of the
  support's lowest entry, so the domain's truncated cross-perplexity
  approximation error shrinks correspondingly.

Weights are true base vs instruct models: ``Qwen/Qwen2.5-3B`` (observer) and
``Qwen/Qwen2.5-3B-Instruct`` (performer) - unlike the Ollama library tags,
which resolve to the same quantized GGUF blob.
"""

from __future__ import annotations

import torch

from ai_sniper.domain.layer1 import InsufficientTextError, LanguageModelPort, TokenObservation


class HuggingFaceLanguageModel(LanguageModelPort):
    """Statistical view over one locally-loaded causal LM."""

    def __init__(self, tokenizer, model, *, top_k: int = 1000, max_token_observed: int = 512) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if max_token_observed < 2:
            raise ValueError("max_token_observed must allow at least two tokens")
        self._tokenizer = tokenizer
        self._model = model
        self._top_k = top_k
        self._max_token_observed = max_token_observed

    def next_token_stats(self, text: str) -> list[TokenObservation]:
        token_ids = self._tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) < 2:
            raise InsufficientTextError(
                f"text must contain at least 2 tokens for layer-1 scoring (got {len(token_ids)})"
            )
        token_ids = token_ids[: self._max_token_observed]
        input_ids = torch.tensor([token_ids], device=self._device())

        with torch.no_grad():
            logits = self._model(input_ids=input_ids).logits
        # Row i of the [L-1, V] matrix is the next-token distribution before
        # token i+1, in float32 for exact values regardless of model dtype.
        log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)[0]

        support = min(self._top_k, int(log_probs.shape[-1]))
        values, indices = torch.topk(log_probs, k=support, dim=-1)

        # Pull everything to CPU once: per-element float()/int() on CUDA
        # tensors costs one device sync each (~100k round trips for a 512-token
        # doc) and dominated scoring time on GPU. The full [L-1, V] matrix is
        # never exploded into Python lists - the actual-token logprob is
        # gathered on device first, so peak RAM stays tens of MB even for
        # 512-token documents against a 151k vocab.
        indices_rows = indices.cpu().tolist()
        values_rows = values.cpu().tolist()
        next_token_ids = token_ids[1 : indices.shape[0] + 1]
        gather_ids = torch.tensor(next_token_ids, dtype=torch.long, device=log_probs.device).unsqueeze(1)
        actual_logprobs = log_probs.gather(1, gather_ids).squeeze(1).cpu().tolist()

        observations = [
            TokenObservation(
                ranked=tuple(zip(indices_row, values_row)),
                next_token_id=next_token_id,
                # Full vocab is available: always exact, never floored.
                actual_logprob=actual_logprob,
                tail_floor=values_row[-1],
            )
            for indices_row, values_row, actual_logprob, next_token_id in zip(
                indices_rows, values_rows, actual_logprobs, next_token_ids
            )
        ]
        return observations

    def _device(self) -> torch.device:
        return getattr(self._model, "device", torch.device("cpu"))
