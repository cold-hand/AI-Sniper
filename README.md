# AI-Sniper

Multi-layered AI text detection. **Layer 1** implements the Binoculars zero-shot
detector from *Spotting LLMs With Binoculars: Zero-Shot Detection of
Machine-Generated Text* (arXiv:2401.12070, ICML 2024), served end-to-end on
Ollama.

**Status (2026-12-05):** the **v3 register-recalibrated weights** are the served build on
8755 (see [Register study + v3 recalibration](#register-study--v3-recalibration-2026-12-05-cut-over-same-day)),
and the served stack is **AI-Sniper only** (8 features, no external API — ZeroGPT stays a
manual comparison lane, see the v4 section). They catch 2026-era literary/reddit-confessional
AI the v2-era razor passed as human (2x AI recall on the classic holdout; ~12% verdict-level
human FPR is the traded cost).
The v2 opt-in run instructions and `*_V2` env vars in the v2 section below remain valid
if you need the old FPR-first behavior; the pre-v3 weights are archived at
`data/calibration_v3/document_weights_superseded_20261205.json`.

## Layer 1 methods

Each method is a class implementing the domain interface
`DetectionMethod.inspect(text: str) -> float` (`src/ai_sniper/domain/layer1/method.py`),
registered in the composition root and reachable through one HTTP endpoint.

| Registry name       | Paper metric | Meaning |
|---------------------|--------------|---------|
| `perplexity`        | log-PPL (Eq. 2)  | Average per-token negative log-likelihood of the text. Per the paper's default formulation (appendix Table 3 / reference code), computed with the performer (instruct) model. |
| `cross_perplexity`  | log-X-PPL (Eq. 3)| Observer-weighted average of the performer's per-token log-likelihood: `-sum_v p_obs(v) log p_perf(v)`. |
| `binoculars` (default) | B (Eq. 4)    | `log-PPL / log-X-PPL`; below the threshold means "most likely AI-generated". |

Scores are raw floats in the paper's log-scale convention. Classification
thresholds (reference repo, Falcon-7B pair): `0.9015310749276843` for F1,
`0.8536432310785527` for 0.01% FPR. The Qwen 3B pair and the quantized GGUF
weights shift these; calibrate thresholds on your own data before trusting
labels. The API returns raw scores, not verdicts.

## Layer 2 & ensemble

Layer 2 is the `desklib/ai-text-detector-v1.01` classifier: a fine-tuned
`microsoft/deberta-v3-large` with a mean-pooling linear head
(`DesklibAIDetectionModel` per the model card). The checkpoint loads with
`strict=True` (no missing/unexpected keys) into the exact same parameter
layout; `inspect(text)` returns the **raw pre-sigmoid logit** so linear
calibration stays well-behaved. Layer 2 always scores ASCII-normalized text
(`’`→`'`, `“”`→`"`, `—`→`--`, deterministic and idempotent, see
`application/text_normalization.py`); the caller's text is never mutated, so
layer-3 stylometry still reads the original string (em-dash density etc.). Texts up to `DESKLIB_MAX_TOKENS` (1024) run
as a single window; longer texts go through sliding windows
(`DESKLIB_WINDOW_STRIDE` between starts, default 512) whose logits are
mean-pooled - one batched forward pass per text either way.

| Endpoint | Body | Response |
|----------|------|----------|
| `POST /layer2/inspect` | `{"text": "...", "method": "desklib"}` (default `desklib`) | `{"method", "score"}` |
| `POST /ensemble/inspect` | `{"text": "..."}` | `{"ai_likelihood", "verdict", "layer_scores"}` |

`layer_scores` covers every registered inspector: `perplexity`,
`cross_perplexity`, `binoculars`, `desklib`, `stylometry`, `llm_judge` (the
judge joins when `ENABLE_LLM_JUDGE` is on). A failing layer is omitted from
`layer_scores` (graceful degradation); the endpoint only errors when every
layer fails. Since the 300-sample calibration the judge is **registered but
weighted out of the ensemble fit** (its rubric scores were anti-correlated with
the label on modern multi-model data; ablation `scripts/weight_ablation.py`
showed CV quality equal and better Thalassa/chat behavior without it, plus no
Ollama cold-start latency). Set weights including `llm_judge` to re-enable.

`ai_likelihood` = `sigmoid(bias + Σ weight_i * score_i) * 100` over the raw
layer scores, with verdict bands `unlikely` < 35 ≤ `uncertain` ≤ 65 < `likely`.
Parameters load from `ENSEMBLE_WEIGHTS_PATH` (default
`config/ensemble_weights.json`; bootstrap weights ship with a positive
`desklib` weight and negative `binoculars` weight - recalibrate before
trusting verdicts).

### Calibrating the ensemble

```bash
# data/calibration.jsonl: one {"text": ..., "label": 0|1} per line (0=human, 1=ai)
.venv/Scripts/python.exe scripts/calibrate_ensemble.py \
    --input data/calibration.jsonl --output config/ensemble_weights.json

# instant weight-only refits (feature pruning etc.) from the persisted matrix
.venv/Scripts/python.exe scripts/refit_weights.py --drop llm_judge
.venv/Scripts/python.exe scripts/weight_ablation.py   # compare feature subsets
```

Scores every sample through **all registered inspectors**, fits scikit-learn
`LogisticRegression` (L2), reports **in-sample and 5-fold CV accuracy /
ROC-AUC** and writes the calibrated `bias`/`weights`. The scored matrix is
persisted to `--matrix` (default `data/calibration_matrix.jsonl`) so follow-up
refits are instant (`--load-matrix`, `refit_weights.py`). Fold count auto-clamps
to per-class counts.

**Current dataset (v1, 300 samples, 150/150):** human = 104 Project Gutenberg
passages (24 books) + 46 English-Wikipedia revisions from 2017-12-31 (provenance
`url`/`revision_ts` per row); AI = 143 fresh generations across qwen2.5-3b-instruct,
llama3.2-3b, glm-5.3-flash:cloud and kimi-k3:cloud (26 prompt genres) + 7 verified
anchors. Raw rows with provenance/prompt live in `data/corpus/`. Build scripts:
`scripts/build_human_samples.py`, `scripts/build_ai_samples.py`,
`scripts/assemble_calibration.py`, `scripts/audit_corpus.py`.

**Live fit v6 (v1-era)** (judge dropped from the *fit* - see below): accuracy 0.9733
in-sample = 5-fold CV, ROC-AUC 0.994, FPR 0.0. Weights: bias −7.81;
cross_perplexity +1.38, desklib +1.37, perplexity +1.01, stylometry +0.33,
binoculars −0.16. Known limit: the human class covers formal/archaic registers
(encyclopedic, pre-1929 prose) - short casual chat lands near the boundary
(≈60% "uncertain"); adding a modern casual human register is the highest-value
dataset follow-up.

### Detector comparison, in-sample, v1-era (10 calibration-corpus samples vs ZeroGPT + Sapling)

Ten samples from the calibration corpus (5 AI: one per generator family + one
extra; 5 human: Gutenberg fiction/science + pre-2018 Wikipedia) scored through
our live `POST /ensemble/inspect` (fit v6), the ZeroGPT web UI and Sapling's
AI detector (driven with a real browser, 2026-11-14). Scores are each tool's
native output; Sapling checks the first 2,000 characters. Raw captures:
`data/comparison/{comparison_samples.json,zerogpt_results.jsonl,sapling_results.jsonl}`.

| sample (label) | AI-Sniper v6 | AI-Sniper L4 | ZeroGPT | Sapling |
|---|---|---|---|---|
| ai-qwen2.5 (ai) | 100.0% likely | 100.0% likely | 100% AI | 100.0% AI |
| ai-qwen2.5-2 (ai) | 100.0% likely | 100.0% likely | 100% AI | 100.0% AI |
| ai-llama3.2 (ai) | 100.0% likely | 100.0% likely | 100% AI | 99.9% AI |
| ai-glm-5.3-flash (ai) | 100.0% likely | 97.0% likely | 100% AI | 99.7% AI |
| ai-kimi-k3 (ai) | 100.0% likely | 98.3% likely | 100% AI | 90.9% AI |
| gutenberg-fiction (human) | 0.0% unlikely | 0.0% unlikely | 0% AI | 0.5% AI |
| gutenberg-fiction-2 (human) | 29.8% unlikely | 0.0% unlikely | 0% AI | **65.4% AI** |
| gutenberg-science (human) | 1.3% unlikely | 0.0% unlikely | 0% AI | 0.0% AI |
| wikipedia-Science (human) | 4.4% unlikely | 0.0% unlikely | 0% AI | 0.1% AI |
| wikipedia-History (human) | 30.8% unlikely | 3.6% unlikely | 0% AI | 18.4% AI |

Same 10 samples: ZeroGPT/Sapling captures are the 2026-11-14 browser runs; the
L4 column is the layer-4 document model (2026-11-14 live re-score,
`data/comparison/layer4_results.jsonl`): **10/10 correct in both directions** -
it also stays at 0% on the archaic-fiction passage Sapling false-flags (65.4%)
and drops wiki-History from v6's boundary-adjacent 30.8% to 3.6%. Caveats stay:
n=10, our own calibration corpus (favorable to us), ZeroGPT saturated outputs,
Sapling first-2,000-chars. Rebuild any time: `scripts/build_comparison_samples.py`
+ `data/comparison/` notes.

### Hybrid-composition cases (mixed provenance, in-sample)

15 more cases where the text is genuinely mixed: human and AI parts spliced at
sentence boundaries, word shares targeted per bucket (5 × 50/50, 5 × 75-AI/25-human,
5 × 75-human/25-AI). Pairs reuse the same human/AI samples as the table above
(one per index), so the ratio is the isolated variable, and AI-first/human-first
order alternates. Builder: `scripts/build_hybrid_samples.py`; raw captures in
`data/comparison/hybrid_samples.json` (+ `hybrid_zerogpt_results.jsonl`,
`hybrid_sapling_results.jsonl`). Scores are per-tool native output (ZeroGPT UI %;
Sapling aggregate "AI-detection score" over the first 2,000 chars).

| case (true AI word share) | AI-Sniper v6 | ZeroGPT | Sapling |
|---|---|---|---|
| hybrid-50-50-1 (48.9%) | 98.4% | 48.9% | 5.1% |
| hybrid-50-50-2 (47.4%) | 99.9% | 47.4% | 4.3% |
| hybrid-50-50-3 (48.1%) | 97.0% | 47.7% | 4.8% |
| hybrid-50-50-4 (50.5%) | 91.8% | 50.0% | 5.7% |
| hybrid-50-50-5 (54.7%) | 100.0% | 54.7% | 5.4% |
| hybrid-75pct-ai-1 (76.6%) | 100.0% | 76.6% | 15.6% |
| hybrid-75pct-ai-2 (75.7%) | 100.0% | 75.7% | 12.1% |
| hybrid-75pct-ai-3 (76.5%) | 99.7% | 76.1% | 34.8% |
| hybrid-75pct-ai-4 (75.8%) | 99.7% | 75.6% | 15.5% |
| hybrid-75pct-ai-5 (75.8%) | 100.0% | 75.8% | 13.7% |
| hybrid-75pct-human-1 (26.9%) | 37.3% | 26.9% | 3.9% |
| hybrid-75pct-human-2 (26.1%) | 60.8% | 26.1% | 1.6% |
| hybrid-75pct-human-3 (32.7%) | 82.4% | 32.3% | 2.8% |
| hybrid-75pct-human-4 (22.2%) | 19.4% | 21.6% | 2.6% |
| hybrid-75pct-human-5 (27.1%) | 94.8% | 27.1% | 4.0% |

Reading, honestly:
- **ZeroGPT interpolated the mix almost perfectly** (every case within ~1 point
  of the true word share). Its free UI turns out to be share-tracking, not a
  binary classifier, on these constructs.
- **AI-Sniper v6 is a document-level classifier, not a share meter**: any sizable
  AI chunk pulls the whole document toward "likely" (50/50 reads 92-100%, 75AI
  reads ~100%). At 75% human the verdict scatters (19-95%) depending mostly on
  which model supplies the 25% AI chunk - formal LLM prose drags scores up hard,
  conversational AI prose barely registers.
- **Sapling massively under-calls mixed text** (4-6% on true 50/50, 12-35% on
  true 75% AI) - its aggregate score does not surface substantial human-lookalike
  AI portions on these hybrids.
- Same smoke-grade caveats as above: n=5 per bucket, junctions are sentence
  splices (a real editor would blend differently), and the AI parts are from our
  own calibration corpus.

Layer-4 re-score through the policy document model (live, 2026-11-14; same
`layer4_results.jsonl` capture): the verdict side changed fundamentally.

| case (true AI word share) | v6 likelihood | L4 likelihood | L4 verdict | L4 policy flag |
|---|---|---|---|---|
| hybrid-50-50-1 (48.9%) | 98.4% likely | 45.3% | uncertain | no |
| hybrid-50-50-2 (47.4%) | 99.9% likely | 99.8% | likely | yes |
| hybrid-50-50-3 (48.1%) | 97.0% likely | 8.4% | unlikely | no |
| hybrid-50-50-4 (50.5%) | 91.8% likely | 96.1% | likely | yes |
| hybrid-50-50-5 (54.7%) | 100.0% likely | 95.9% | likely | yes |
| hybrid-75pct-ai-1 (76.6%) | 100.0% likely | 99.9% | likely | yes |
| hybrid-75pct-ai-2 (75.7%) | 100.0% likely | 100.0% | likely | yes |
| hybrid-75pct-ai-3 (76.5%) | 99.7% likely | 32.5% | unlikely | no |
| hybrid-75pct-ai-4 (75.8%) | 99.7% likely | 98.2% | likely | yes |
| hybrid-75pct-ai-5 (75.8%) | 100.0% likely | 100.0% | likely | yes |
| hybrid-75pct-human-1 (26.9%) | 37.3% | 0.0% | unlikely | no |
| hybrid-75pct-human-2 (26.1%) | 60.8% | 0.0% | unlikely | no |
| hybrid-75pct-human-3 (32.7%) | 82.4% likely | 3.6% | unlikely | no |
| hybrid-75pct-human-4 (22.2%) | 19.4% | 0.0% | unlikely | no |
| hybrid-75pct-human-5 (27.1%) | 94.8% likely | 9.4% | unlikely | no |

- **75%-human hybrids: v6 false-flagged 3/5 as "likely"; L4 flags 0/5** - the
  policy labels did exactly what the rule wants (75% human + 25% AI passes).
- 75%-AI: 4/5 flagged; hybrid-75pct-ai-3 under-called (32.5% unlikely) and its
  estimated_ai_share of 100.0% is the only part of the payload that still
  says "substantially AI" - a known judge/feature miss worth inspecting.
- 50/50: v6 screamed "likely" on all five; L4 surfaces 3/5 for review, reads
  one as uncertain and one as plainly human - honest ambiguity on a construct
  the rule considers ambiguous.

## Layer 4 (windowed AI-share + policy document model)

### Definitions (exposed by `POST /ensemble/inspect`, never conflated)

- `ai_likelihood` (0-100): probability the post is FULLY AI-written - the
  moderation-relevant quantity.
- `estimated_ai_share` (0-100): word-weighted share of the post that looks
  AI-written, from per-sentence calibrated probabilities.
- Review policy (config, not code - `SHARE_REVIEW_THRESHOLD`, default 70):
  `review_policy.flag_for_review` = ai_likelihood > 65 AND estimated_ai_share
  >= threshold. Mixed posts surface for human review; never auto-labeled.

### Pipeline

- `domain/layer4/windows.py` - Reddit-aware sentence splitter (punctuation AND
  newlines; bullets and emoji-preserving; no empty lines) and word-based
  overlapping windows (WINDOW_WORDS/WINDOW_STRIDE_WORDS env; default chosen by
  the sweep below; windows always end on sentence boundaries; short docs are a
  single window). Window scores map back to sentences as the average over
  their covering windows; share = word-weighted fraction of sentences with
  calibrated probability >= 0.5.
- Segment calibrator: a one-variable logistic on the desklib raw window logit
  (`config/segment_calibration.json`), fitted on windows labeled by their
  AI-word-share >= 0.5 from per-sentence provenance
  (`data/calibration_layer4.jsonl`). Desklib logits run in one batched
  inference per document (`WindowedDesklibMethod`), keeping the
  `AsciiNormalizedMethod` decoration.
- Document features: window_logit_mean / p90 / std, estimated_ai_share,
  binoculars, stylometry, llm_judge, llm_judge_specificity (the judge runs
  ONCE on the full raw document and now also answers "does this contain
  specific, personal details and ideas, or generic content?").
- Policy training labels: human and AI-polished human (light + heavy, 4
  models) = 0 allowed; fully AI and AI-lightly-edited = 1 not allowed; 50/50
  hybrids excluded (ambiguous under the rule).

### Calibration results (v1 training data; superseded by the v2 fits below)

- Layer-4 data: 344 rows (150 human + 150 AI corpus + 15 provenance hybrids +
  12 light / 12 heavy AI-polish across 4 models + 12 AI-lightly-edited).
- Window sweep (calibration only, 5-fold CV): 60w 0.8616 / 90w 0.881 / 120w
  0.902 / **180w 0.9102 (AUC 0.9827) -> chosen** (`config/window_choice.json`,
  stride 90; Settings falls back to it when WINDOW_WORDS is unset).
- Segment calibrator at 180w: 787 windows, CV accuracy 0.9102, CV-AUC 0.9827
  (bias -0.627, weight +0.823).
- Document model (140 stratified rows, 76 human / 64 ai): accuracy 0.9857 =
  CV 0.9857, ROC-AUC 0.9998. Weights: window_logit_p90 +0.83 (largest),
  window_logit_mean +0.38, std +0.46, share +0.095, binoculars -0.08,
  stylometry -0.10, llm_judge -0.06, llm_judge_specificity +0.28; the two
  judge coefficients are small and plausibly collinear-correcting.

### Held-out results (data/heldout/, 43 rows, no leakage: SHA-256 checked)

Sources are NEW: 8 pre-2016-07 Wikipedia revisions + later-offset Gutenberg
paragraphs + 10 fresh generations on new causal topics + 9 polished/edited
variants + 12 hybrids (true share recorded per row).

| metric (held-out, review rule) | result |
|---|---|
| detection rate, fully AI | 5/10 = 50.0% |
| detection rate, AI lightly edited | 2/3 = 66.7% |
| FALSE-positive rate, pure human | 1/12 = 8.3% |
| FALSE-positive rate, AI-polished (LIGHT) | 0/3 = 0.0% |
| FALSE-positive rate, AI-polished (HEAVY) | 2/3 = 66.7% |
| FALSE-positive rate, 75%-human hybrids | 1/4 = 25.0% |
| share MAE on hybrids (n=12) | 48.7 points |
| held-out segment accuracy / AUC (n=71) | 0.5634 / 0.4761 |
| length buckets (mean estimated share) | <100w 66.7% / 100-300w 51.5% / >300w 25.3% |

Reading this honestly: on calibration corpus material layer 4 works (CV
0.986, share tracks construction), but on FRESH sources the desklib window
signal barely separates casual short AI posts from archival human writing
(segment AUC ~0.48), which also drags the share meter (bimodal 0%/100%
estimates, ~49-point MAE). Light AI-polish passes the review rule as intended
(0/3 flagged); HEAVY AI-polish is currently indistinguishable from fully-AI
(2/3 flagged) - the current policy would surface those to a moderator rather
than auto-pass them, which is the conservative failure mode. Detection of
casual fully-AI posts is only 50%. ZeroGPT/Sapling official-API comparison
requires `ZERO_GPT_API_KEY` / `SAPLING_API_KEY` env vars (Sapling caps ~6k
characters per call); the evaluation skips them with a printed note when the
keys are absent.

## Layer 3 (stylometry + qualitative judge)

Both layer-3 inspectors receive the **raw, un-normalized text** - stylometry
measures em-dash density, so `AsciiNormalizedMethod` must never wrap them.

- `domain/layer3/stylometry.py` (pure, deterministic, bounded 0-10):
  `0.6*dashes/100w + 0.4*semicolons/100w + 1.5*trope-markers/100w +
  3.0*inverse-CV(sentence-length uniformity)`, clamped to [0, 10]. Trope
  markers: "not just", "wasn[''t] that", "only to find", "realized the real"
  (case-insensitive, typographic-apostrophe variant included). It catches
  stylized AI fiction the statistical layers miss (Thalassa-style paragraphs
  score ~5.3 while desklib reads them human-ish); formal LLM prose scores
  low here, which desklib covers instead.
- `infrastructure/layer3/ollama_judge.py`: `llm_judge` queries the local
  Ollama server via `/api/chat` (`format: "json"`, `temperature: 0.0`,
  `OLLAMA_JUDGE_MODEL` default `qwen2.5:3b-instruct`) with a strict forensic
  literary-critic rubric. Returns the clamped 1.0-5.0 float (1 = organic
  human with natural imperfections, 5 = heavily synthetic LLM prose).
  Unreachable Ollama raises `LlmJudgeUnavailableError`; malformed replies
  raise `LlmJudgeResponseError` - both are omitted from the ensemble
  gracefully. Toggle with `ENABLE_LLM_JUDGE=true|false` (default true).

| `ENABLE_LLM_JUDGE` | `true`                   | Layer-3 Ollama judge toggle |
| `OLLAMA_JUDGE_MODEL` | `qwen2.5:3b-instruct`  | Judge chat model |

## Models & provider

`LAYER1_PROVIDER` selects the layer-1 backend (default `huggingface`):

### huggingface (default) - single-pass, exact, true base weights

- Observer: `Qwen/Qwen2.5-3B` (`HF_OBSERVER_MODEL`)
- Performer: `Qwen/Qwen2.5-3B-Instruct` (`HF_PERFORMER_MODEL`)
- One `torch.no_grad()` forward pass **per model per request** (exact
  full-vocabulary `log_softmax` in float32), so scoring runs in ~1 second
  instead of Ollama's per-position request rounds.
- The true base and instruct checkpoints are used - the Ollama library tags
  `qwen2.5:3b` / `qwen2.5:3b-instruct` both resolve to the same quantized
  GGUF blob (identical digest), which cannot implement the two-model
  construction faithfully.
- Adapter emits domain `TokenObservation`s: `actual_logprob` is the exact
  log-prob of the real next token (never floored), `ranked` is the
  top-`HF_TOP_K` support (default 1000) with `tail_floor` as its lowest
  entry, so the domain's truncated cross-perplexity approximation error is
  far smaller than Ollama's top-20.
- Weight downloads happen once (`~12 GB total`). **`C:` has limited space on
  this machine - set `HF_CACHE_DIR=D:\hf-cache` (user env) to place the hub
  cache on D:.** Models are cached as process singletons at startup.
- 2x bf16 3B models (~12.4 GB) exceed this machine's 12 GB GPU; `device_map="auto"`
  will offload layers to CPU, which slows scoring to seconds-per-forward. On a
  12 GB card set `LOAD_IN_4BIT=true` (bitsandbytes, already in this venv) for
  fully-resident weights and ~1 s per scored document - recommended.
- The reference thresholds (`0.8536` low-FPR / `0.9015` accuracy) were
  calibrated on the falcon-7b pair. B values scale differently with other
  pairs (e.g. Qwen2.5-3B's own scores sit near 1.0-1.4 on this smoke's texts),
  so per the paper's own guidance, recalibrate the threshold on data you
  control before trusting verdict labels. The API returns raw scores.
  Quantization also shifts scores (4-bit moved one smoke text's X-PPL from
  3.13 to 3.80 vs bf16), so calibrate in the serving mode (`LOAD_IN_4BIT`).
- `DEVICE` env var overrides placement (`cuda` default when available, else
  `cpu`).

### ollama - incremental per-position scoring

- Observer: `qwen2.5:3b`, performer: `qwen2.5:3b-instruct` on the server
  (`OLLAMA_BASE_URL`, default `http://127.0.0.1:11434`). Both share the
  Qwen2.5 tokenizer, which the method requires; note the identical-weights
  caveat above makes scores directional only.

## How scoring works on Ollama (and its fidelity limits)

Ollama (verified on 0.40.16) only reports logprobs for *generated* tokens,
capped at `top_logprobs=20`, and exposes no tokenize/prompt-logprob endpoints.
The adapter therefore scores a text as follows:

1. The text is tokenized locally with the small tokenizer files of
   `HF_TOKENIZER_REPO` (tokenizer.json only - no model weights are used
   outside Ollama).
2. For every token position, the decoded prefix is sent as a `raw` prompt
   with `num_predict=1` and `logprobs`; the distribution over the next token
   is collected from the top-20 candidates. Prefixes that would re-tokenize
   differently (BPE merge artifacts) are skipped, and prefix token counts are
   what the model itself scores, so positions stay aligned across the two
   models.
3. When the actually-next token is not among the top-20, its log-likelihood
   is estimated by the tail floor (logprob of the 20th-ranked candidate), a
   conservative bound. Truncated supports are renormalized in the
   cross-perplexity sum.
4. Sampling options are pinned (`temperature=1.0, top_k=0, top_p=1.0,
   min_p=0, repeat_penalty=1.0`) for every scoring request on both models.

Documented consequences: `perplexity` tends to under-estimate for unseen
tokens, and `cross_perplexity` truncates the observer's support to its top-20.
The pure math itself is exact (see `domain/layer1/metrics.py` and its unit
tests); fidelity is bounded by what Ollama reports. These same effects apply
to any serving stack exposing only top-k logprobs.

Speed: every position costs one HTTP request per model (cheap prompt-cached
prefills). Expect ~2-3 requests/second of wall time per model on a laptop;
512 observed tokens is the configured ceiling (`MAX_TOKEN_OBSERVED`).

## Run

```bash
# one-time user environment for the default huggingface provider (C: is short on space):
setx HF_CACHE_DIR "D:\hf-cache"
npm run start            # uvicorn on 127.0.0.1:8755 (package.json script)
```

First startup with the huggingface provider downloads the model weights once
(~12 GB into `HF_CACHE_DIR` for layer 1, ~1.7 GB for the layer-2 desklib
classifier) and loads them as singletons; subsequent starts load from disk.
For the Ollama provider instead: `ollama pull qwen2.5:3b &&
ollama pull qwen2.5:3b-instruct`, then set `LAYER1_PROVIDER=ollama`.

### Endpoints

```bash
curl http://127.0.0.1:8755/layer1/methods
curl -X POST http://127.0.0.1:8755/layer1/inspect \
     -H "content-type: application/json" \
     -d '{"text": "Dr. Capy Cosmos, a capybara unlike any other, ..."}'
# -> {"method": "binoculars", "score": 0.73}
```

`POST /layer1/inspect` accepts `{"text": "...", "method": "perplexity"}`;
omit `method` for the default (`binoculars`). Errors: blank/short text -> 422,
unknown method -> 400, Ollama unavailable -> 502.

### Scripts

```bash
npm run test                                                  # pytest via the venv
.venv/Scripts/python.exe scripts/smoke_layer1.py              # real-model smoke test
```

## Configuration (environment variables)

| Variable            | Default                  | Meaning |
|---------------------|--------------------------|---------|
| `LAYER1_PROVIDER`   | `huggingface`            | `huggingface` or `ollama` scoring backend |
| `OLLAMA_BASE_URL`   | `http://127.0.0.1:11434` | Ollama server |
| `OBSERVER_MODEL`    | `qwen2.5:3b`             | Ollama observer tag |
| `PERFORMER_MODEL`   | `qwen2.5:3b-instruct`    | Ollama performer tag |
| `HF_OBSERVER_MODEL` | `Qwen/Qwen2.5-3B`        | HuggingFace observer repo |
| `HF_PERFORMER_MODEL`| `Qwen/Qwen2.5-3B-Instruct` | HuggingFace performer repo |
| `HF_TOP_K`          | `1000`                   | Logit-support depth passed to domain math |
| `DEVICE`            | `cuda` if available      | Model placement override |
| `LOAD_IN_4BIT`      | `false`                  | bitsandbytes quantized loading |
| `DESKLIB_MODEL`     | `desklib/ai-text-detector-v1.01` | Layer-2 classifier repo |
| `DESKLIB_MAX_TOKENS`| `1024`                   | Desklib window size |
| `DESKLIB_WINDOW_STRIDE` | `512`                | Sliding-window stride |
| `ENSEMBLE_WEIGHTS_PATH` | `config/ensemble_weights.json` | Calibrated ensemble parameters |
| `ENABLE_LLM_JUDGE` | `true` | Layer-3 Ollama judge toggle |
| `OLLAMA_JUDGE_MODEL` | `qwen2.5:3b-instruct` | Judge chat model |
| `TOP_LOGPROBS`      | `20`                     | Ollama provider only (provider cap) |
| `MAX_TOKEN_OBSERVED`| `512`                    | Paper's document cap |
| `HF_CACHE_DIR`      | hub default              | Where HF weights/tokenizers are stored |
| `HF_TOKENIZER_REPO` | `Qwen/Qwen2.5-3B`        | Ollama provider's local tokenizer source |
| `KEEP_ALIVE`        | `30m`                    | Ollama model residency |
| `REQUEST_TIMEOUT_S` | `300`                    | Per-request HTTP timeout |

## Architecture

Strict N-tier DDD per AGENTS.md - `domain` (pure business rules, no framework
or I/O dependencies), `application` (use cases + owned ports), `infrastructure`
(Ollama client/adapter, local tokenization, method registry, IoC container),
`presentation` (FastAPI DTOs and pass-through routes in
`presentation/http/routes.py`). Components depend only on interfaces;
constructor injection everywhere; the composition root is
`infrastructure/container.py`. Unit tests never touch real infrastructure:
Ollama is exercised through fakes (recorded HTTP transport), live models are
only exercised by `scripts/smoke_layer1.py`.

### Frozen held-out evaluation (v1, 2026-11-15, single run, no tuning)

Dataset: 505 fresh documents built after a freeze (commit `9b1405ee`, weights/config SHAs
verified before scoring). Human side: 150 pre-2022 Reddit posts (Webis-TLDR-17, CC BY 4.0,
subreddit spread, 50/50/50 length buckets) + 60 AI-polished human posts (60 light + 60 heavy,
2 models) + 60 constructed splice hybrids (30 sentence-level, 30 paragraph-level; targets
25/50/75% AI share). AI side: 150 posts from minimax-m3.1-flash:cloud, deepseek-v4-pro:cloud,
kimi-k2.7-code:cloud (none used in calibration), plus 25 hand-edited AI posts (document-level
labels only; original pre-edit texts were overwritten in place, so sentence-level provenance
is unavailable for them). Leakage gate: normalized-hash + 12-word shingles vs calibration
corpora, all passed. ZeroGPT and Sapling legs skipped (no API keys configured).

| Metric (policy = flag for review) | Value [95% CI] | n |
|---|---|---|
| FPR humans | 0.7% [0.1, 3.7] | 150 |
| FPR polished light | 0.0% [0.0, 6.0] | 60 |
| FPR polished heavy | 0.0% [0.0, 6.0] | 60 |
| Detection, fully AI | **15.3% [10.4, 22.0]** | 150 |
| Detection, AI hand-edited | 8.0% [2.2, 25.0] | 25 |
| Detection, hybrids (share ≥ 70%) | 5.6% [1.0, 25.8] | 18 |
| ROC-AUC (ai_likelihood, 505 docs) | 0.723 | 505 |
| Share MAE (hybrids) | 47.2 points | 60 |
| Per-sentence segment accuracy (hybrids) | 63.2% | 60 hybrids |

Per length bucket (AI flag rate): under-100 12.5%, 100–300 12.5%, over-300 20.4%.
Per human category: all landed in "other" (FPR 0.4%, n=270); per-bucket human FPR ≤ 2.0%.

**Reading it honestly:** the detector almost never false-positives (usable as a high-precision
flag), but recall on genuinely AI-generated 2026-era models is far below the 98.9% in-sample
number. The calibration corpus (formal AI prose from qwen/llama/glm/kimi families) does not
represent what cheap cloud models produce now. The weights are calibration-frozen and were NOT
retuned on this set — this table is the honest generalization gap, and it falsifies the
calibration-corpus accuracy headline for in-the-wild use. The next iteration needs calibration
data drawn from generator families like the above (with human review), an external labeling
check, and re-fitting before any deployment claim.

Scope: Reddit-style short/medium posts only; no poetry, essays, or non-English text.
Caveats: hybrids are splice-constructed (register artifacts); subreddit category coverage is
thin outside common subs; third-party detectors untested (no keys); human corpus predates the
current internet era (2022 cutoff) by design. The 0.723 AUC / 15.3% recall above is the number
this recalibration existed to fix.

## Recalibration 2026-11-30

### Why

The v1 freeze exposed what the in-sample calibration could not: AI-text generators moved on.
The 2024-era corpus (qwen2.5 / llama3.2 / glm / kimi-k3) under-represented minimax-m3.1-flash,
deepseek-v4-pro and kimi-k2.7-code, so the fitted stack memorized stale artifacts
(binoculars learned the wrong sign: standalone AUC 0.34 on 2026 AI; desklib carried everything,
about right at ~0.82). Judge verdicts were noise on this distribution. The fix was refit, not
retuning: fresh data, fresh fits, new freeze, fresh untouched holdout.

### Data (all leakage-gated against every sealed corpus)

- Fresh humans: 280 Webis-TLDR-17 posts via fresh seed (169 subreddits; 25-3000 words) ->
  180 train / 100 holdout. Disjoint from v1 sampling by construction (different seed, disjoint id space).
- Fresh AI: 360 generations (120 per model, seeds 3101/4202/5303; minimax-m3.1-flash,
  deepseek-v4-pro, kimi-k2.7-code) — 270 train (90/model) / 90 holdout. Never generated with
  any generator present in calibration.
- Fresh polish: 60 light/heavy rewrites of fresh humans (36 train / 24 holdout), plus 37 more
  for the v2.1 holdout (16 of them heavy).
- Fresh splice hybrids: 72 training hybrids (layer-4 provenance: 3+ donors, share targets 0.25/0.50/0.75,
  realized mean 56%, 32 with doc-label 1) + 36 holdout-only hybrids (0.35/0.60/0.85 targets,
  realized mean 62%, 12 with doc-label 1). Per-sentence provenance retained.
- v1 calibration corpus was RETAINED in training (mixed-era fit is intentional: it keeps old
  generator families in view). The v1 frozen holdout was NEVER read by any fit.

### Fit results (train only; no holdout contact)

| fit | result |
|---|---|
| ensemble v2 (judge excluded) | CV 0.955 AUC, 0.868 acc; weights: cross_ppl +2.59, desklib +0.90, binoculars −0.86, stylometry −0.80, perplexity −0.32 |
| segment calibrator v2 (180w unchanged) | bias −0.218, desklib_logit +0.596 (v1 was bias -0.63/weight +0.82) |
| document model v2 (200-row stratified, judge kept) | CV 0.944 AUC, 0.910 acc; judge specificity +2.59 dominant; binoculars +0.56; window p90 +0.38 / std +0.39; share −0.006 |
| train_mix.jsonl | 786 rows (300 v1 + 180 humans + 270 AI + 36 polished) |

### Frozen v2 evaluation (2026-11-30, one run, holdout never fitted)

`data/calibration_v2/holdout_v2.jsonl`, 214 rows; freeze `data/calibration_v2/FROZEN_V2.json`
(weights = `config/*_v2.json`, commit 338c140); results in
`data/calibration_v2/results/summary.md`.

| metric | v2 |
|---|---|
| ROC-AUC | **0.842** |
| Detection, fully-AI | **34.4% [25.4, 44.7]** |
| FPR humans | 1.0% [0.2, 5.4] (n=100) |
| FPR polished light | 0.0% (n=12) |
| FPR polished heavy | 16.7% (n=12) |
| hybrids | not in this holdout (added in v2.1) |

### Frozen v2.1 evaluation (2026-11-30, one run, same weights, extended holdout)

Same weights (commit 338c140), extended holdout `holdout_v2_1.jsonl` (287 rows = v2 holdout +
37 more polished + 36 holdout-only splice hybrids; `FROZEN_V2_1.json`); results in
`data/calibration_v2/results_v2_1/summary.md`.

| metric | v2.1 |
|---|---|
| ROC-AUC | **0.817** |
| Detection, fully-AI | 32.2% [23.5, 42.4] |
| FPR humans | 1.0% [0.2, 5.4] |
| FPR polished light | 3.3% [0.6, 16.7] (n=30) |
| FPR polished heavy | **16.1% [7.1, 32.6] (n=31) - real, not sampling noise** |
| Detection, hybrids (doc-label 1) | **8.3% [1.5, 35.4]** |
| Hybrid share MAE / segment accuracy | 55 pts / 47.5% |

Honest read: recall roughly doubled over v1 at the same human FPR, but (a) heavy-polished
human prose fools everything currently in the stack (~1 in 6 flagged), and (b) the document
model does NOT localize AI spans in short posts (segment accuracy ~chance) — the windowed
share estimate is not trustworthy as evidence, only as a coarse signal. Next levers are a
bigger heavy-polish training slice and sentence-level supervision, not threshold tweaks.

### External detectors (same 287 rows, same labels)

| detector | ROC-AUC | FPR @0.5 | TPR @0.5 |
|---|---|---|---|
| **AI-Sniper v2** | **0.817** | (policy-gated) | recall 32-34% at policy |
| Hello-SimpleAI/chatgpt-detector-roberta | 0.683 | 2.2% | 1.0% |
| fakespot-ai/roberta-base-ai-text-detection-v1 | 0.677 | 14.1% | 33.3% |
| openai-community/roberta-base-openai-detector | 0.478 | 5.4% | 2.0% |

(All three open baselines are 2023-era; details and per-row scores in
`data/calibration_v2/results_v2_1/external_comparison.md`.) ZeroGPT/Sapling remain untested at
scale - `ZEROGPT_API_KEY` absent. A 20-item manual spot-check pack exists at
`data/calibration_v2/zerogpt_pack/` (AI 5 / hybrids 5 / humans 5 / heavy-polish 5); verdicts
recorded there: ZeroGPT caught 9/10 AI-ish texts, 5/5 raw humans clean, but flagged 3/5
heavy-polished humans. Not a calibrated measurement; directional only.

### Running the v2 weights

Default `config/*.json` remain the v1 weights for backwards compatibility. v2 is opt-in via env:

```bash
HF_CACHE_DIR=D:/hf-cache HF_HOME=D:/hf-home DEVICE=cuda LOAD_IN_4BIT=true \
HF_HUB_DISABLE_SYMLINKS_WARNING=1 ENABLE_LLM_JUDGE=true \
ENSEMBLE_WEIGHTS_PATH=config/ensemble_weights_v2.json \
SEGMENT_CALIBRATION_PATH=config/segment_calibration_v2.json \
DOCUMENT_WEIGHTS_PATH=config/document_weights_v2.json \
.venv/Scripts/python.exe -m uvicorn --app-dir src ai_sniper.main:app --host 127.0.0.1 --port 8756
```

The v1 reference instance keeps running on 8755. Judge must stay ENABLED for v2: the document
model was fitted with `llm_judge_specificity` as a feature. Historical note: the default
`config/*.json` no longer hold v1 weights — they carry the recalibration lineage that
8755 serves (post-v2 until 2026-12-05, sha 73a9d3f9…, then v3, sha cba5be4c…); every step's
hashes are recorded in `data/calibration_v3/FROZEN_V3.json` and the superseded files are
archived under `data/calibration_v3/`. The v2 artifacts remain opt-in via the env vars above.

### Register study + v3 recalibration (2026-12-05, cut over same day)

The served model confidently read two hand-verified AI texts as human ( literary sci-fi
passage and an Opus 5.5 reddit-confessional post: 0.0004% / 0.0022% ) while every
open-weights external detector missed them too (roberta-openai 0/0%, chatgpt-detector 3.4%/1.1%,
fakespot 2.4%/41.2%); ZeroGPT (manual pack) flagged both. Controlled register study
(`scripts/build_register_probe.py`, frozen results in `data/corpus/ai_registers_v3_scored.jsonl`):
112 long-form AI pieces (literary fiction + reddit-confessional) from every live generator
showed qwen-family rows caught 16/16 (self-detection: our binoculars/perplexity backbone is
qwen-calibrated) while 2026 cloud models sat inside the human cloud on window logits —
desklib AUC 0.86 with heavily overlapping tails.

v3 recalibration (full re-score of a 648-row layer-4 corpus under one consistent 4-bit
container; corpus `data/calibration_v3/layer4_v3.jsonl`, fit report: accuracy 0.852 / roc_auc
0.930 / cv_auc 0.890, weights in `config/document_weights_v3_candidate.json`), frozen BEFORE
the held-out run (`data/calibration_v3/FROZEN_V3.json`, commit b379128) and evaluated ONCE
(`scripts/eval_v3.py`, checkpoint-guarded):

| metric | v2-era served | v3 candidate |
|---|---|---|
| v2.1-holdout ROC-AUC (regression block) | 0.817 | 0.863 |
| v2.1 AI recall @65 | 32.2% | 66.7% (all non-qwen models) |
| fresh literary-AI recall @65 | ~0 | 65% (minimax 4/4, deepseek 3/4, kimi 3/4) |
| fresh reddit-AI recall @65 | ~0 | 20-25% (most of the register still conceded) |
| v2.1 human FPR @65 | 1.0% | 12.4% [8.4, 18.0] |
| fresh long-human FPR @65 | — | 11.7% [5.8, 22.2] |
| review-policy flag FPR (likelihood>65 AND share>=70) | ~1% | 2.7% / 1.7% fresh — the share gate hides humans, but the VERDICT band is likelihood-only and still misreads them |

Honest reading: v3 doubles AI catch on the classic mix and rescues the literary register
(via binoculars + judge-specificity leaning on the razor; window-logit_std collapsed to ~0
once long-register humans were added), at the cost of ~12% user-visible human
mis-verdicts (the v3 fit crosses them; several humans read 66-82% with window logits deep
in the human cloud). The reddit-confessional register stays desklib-invisible. ZeroGPT official-API as an added feature is the planned v4 lever for the
reddit register (provider shipped: `ZERO_GPT_ENABLED` + `ZERO_GPT_API_KEY`, offline-tested).

**CUTOVER (2026-12-05):** v3 is now the served build. `config/document_weights.json` carries the
v3 weights (sha cba5be4c…, identical to `config/document_weights_v3_candidate.json`); the
superseded pre-v3 file is kept at
`data/calibration_v3/document_weights_superseded_20261205.json`. Live-verified on 8755:
Meridian passage 0.0004% -> 81.1% likely, Opus post 0.0022% -> 88.8% likely. The v2-era
behavior remains reproducible by serving
`data/calibration_v3/document_weights_superseded_20261205.json` via `DOCUMENT_WEIGHTS_PATH`.

#### v4 (ZeroGPT 9th feature) - frozen, evaluated, cutover pending decision

The scored ZeroGPT register matrix (AUC **1.000** on 232 rows: 60/60 reddit AI at 100,
111/112 AI >= 80, one Austen-excerpt human FP at 100) motivated the ninth feature:
`calibrate_ensemble.py --document --zerogpt-scores <file>` joins the API-scored vectors
(`data/calibration_v3/zerogpt_v4_scores.jsonl`, fit lane only) as `zl4-<row id>`.
Fit: acc 0.968 / AUC 0.992 / **CV-AUC 0.984** (bias -3.44; `zerogpt` weight +0.0693 x a
0-100 feature = a +-6.9 binary expert; judge_spec +2.11; p90 collapsed).
Frozen (`FROZEN_V4.json`, commit 72166b4) and evaluated ONCE (`scripts/eval_v4.py`,
381 rows; ZeroGPT features through a deterministic precomputed stub client wired via
`Container(zerogpt_client_factory=...)` - no live API, exact served path):

| class | n | v3 | v4 |
|---|---|---|---|
| fresh clean humans | 60 | 7 flagged (11.7%) | **0** (worst 20.1%) |
| fresh AI (4 cloud models, both registers) | 35 | 16 (46%) | **35/35 (100%)** |
| classic clean humans | 100 | ~1% | **1 (1.0%)** |
| AI-polished/hybrid human posts (label 0, review class) | 85 | scattered | 26 at >65 - ZeroGPT flags 26; surfaces the polish residue |
| classic AI incl. polish-AI | 102 | 68 (66.7%) | **101 (99.0%)** (miss: hyh2-021 splice) |
| AUC fresh / classic | | 0.873 / 0.863 | **1.000 / 0.971** |

Reporting rule learned: never print one "human FPR" over label-0 rows - the polish2/2b and
hyh2 rows are AI-edited content and ZeroGPT flags them BY DESIGN; separate clean vs edited
classes or the number is meaningless.

**PRODUCT DECISION (2026-12-05, Erica): the SERVED stack is AI-Sniper only — 8-feature,
no external API.** v4 is an archived comparison result, never served (its fit depends on a
per-request ZeroGPT call). 8755 runs WITHOUT `ZERO_GPT_ENABLED`; the zerogpt methods
disappear from `/layer1/methods`. ZeroGPT remains a MANUAL COMPARISON lane only: run the
offline scripts with the env exported (`set -a; source .env; set +a; export ZERO_GPT_ENABLED=true`),
e.g. `python scripts/probe_zerogpt.py <text-file>` or `scripts/score_zerogpt_registers.py`.
Never wire ZeroGPT into the served container or future serving weights; comparison-only usage
does not depend on the server.

### Known rough edges

- External spot-checks via the manual lane (2026-12-05, Erica, real-world free-tier
  generators, ~300+ word samples): ChatGPT free 93%, Gemini 97%, Claude Opus 5.5 88.8%,
  Claude Sonnet 5.5 99% - all caught by the served v3 stack. A shorter Sonnet sample read
  6.7%: sub-300-word inputs under-sample the window/judge features (see judge 200-word
  minimum below) - length is part of the contract, not a bug. Known open classes remain:
  unseen-generator creative/roleplay prose (e.g. nemotron 3.5 AITA: 29.8% served vs
  ZeroGPT 100 in the manual lane) and register reddit-confessional AI (~20-25% recall).
- Hybrid/AI-id collision across generator files (cosmetic only; see FROZEN_V2 known_issues).
- Calibration corpora skew Reddit-casual; poetry, email, news, academic prose are out of scope.
- `README` historical sections above (v1-era in-sample numbers) are kept for provenance; the
  numbers that describe current behavior are in this section.
