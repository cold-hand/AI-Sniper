"""IoC composition root: binds infrastructure to the application/domain ports."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from ai_sniper.application import (
    InspectEnsembleUseCase,
    InspectTextUseCase,
    MethodRegistry,
    UnknownMethodError,
)
from ai_sniper.application.observability import NoopObservationSink
from ai_sniper.application.document_use_case import InspectDocumentUseCase
from ai_sniper.domain.ensemble import LogisticEnsembleScorer
from ai_sniper.domain.layer1 import (
    BinocularsMethod,
    CrossPerplexityMethod,
    DetectionMethod,
    PerplexityMethod,
)
from ai_sniper.domain.layer3 import StylometryMethod

from .config import Settings
from .ensemble_weights import EnsembleWeights, load_ensemble_weights
from .calibration import load_segment_weights
from .method_registry import InMemoryMethodRegistry
from .ollama import OllamaClient, OllamaLanguageModel
from .serialized_inspect_use_case import SerializedInspectUseCase
from .tokenization import load_local_tokenizer

DEFAULT_METHOD_NAME = "binoculars"
LAYER2_DEFAULT_METHOD = "desklib"
DESKLIB_PAD_TOKEN_ID = 0  # desklib/ai-text-detector-v1.01 config pad_token_id
_PROVIDERS = ("huggingface", "ollama")


class Container:
    """Wires every collaborator once, at application bootstrap.

    ``layer1_provider`` selects the layer-1 scoring backend behind the same
    domain ports: "huggingface" loads local transformers models (single
    forward pass, exact full-vocab logits), "ollama" scores through the local
    Ollama server. Layer 2 (desklib) always runs locally on torch and is
    independent of that choice; the calibrated ensemble runs every registered
    feature method through one shared scoring lock.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        client_factory: Callable[[Settings], object] | None = None,
        tokenizer_factory: Callable[[Settings], object] | None = None,
        hf_model_factory: Callable[[Settings, str], object] | None = None,
        hf_tokenizer_factory: Callable[[Settings], object] | None = None,
        desklib_model_factory: Callable[[Settings, str], object] | None = None,
        desklib_tokenizer_factory: Callable[[Settings], object] | None = None,
        judge_client_factory: Callable[[Settings], object] | None = None,
        zerogpt_client_factory: Callable[[Settings], object] | None = None,
        ensemble_loader: Callable[[Settings], EnsembleWeights] | None = None,
        observability_factory: Callable[[Settings, str | None], object] | None = None,
    ) -> None:
        self._settings = settings
        self._client_factory = client_factory or self._default_client_factory
        self._tokenizer_factory = tokenizer_factory or self._default_tokenizer_factory
        self._hf_model_factory = hf_model_factory or self._default_hf_model_factory
        self._hf_tokenizer_factory = hf_tokenizer_factory or self._default_hf_tokenizer_factory
        self._desklib_model_factory = desklib_model_factory or self._default_desklib_model_factory
        self._desklib_tokenizer_factory = desklib_tokenizer_factory or self._default_desklib_tokenizer_factory
        self._judge_client_factory = judge_client_factory or self._default_judge_client_factory
        self._zerogpt_client_factory = zerogpt_client_factory or self._default_zerogpt_client_factory
        self._ensemble_loader = ensemble_loader or self._default_ensemble_loader
        self._observability_factory = observability_factory or self._default_observability_factory
        self._client: object | None = None
        self._observer: object | None = None
        self._performer: object | None = None
        self._registry: InMemoryMethodRegistry | None = None
        self._use_case: InspectTextUseCase | None = None
        self._ensemble_use_case: InspectEnsembleUseCase | None = None
        self._ensemble_features: list[str] = []
        self._tokenizer: object | None = None
        self._observability: object | None = None
        self._built = False

    # --- construction ------------------------------------------------------

    def build(self) -> None:
        """Instantiate and wire all collaborators. Safe to call twice."""
        if self._built:
            return
        if self._settings.cloud_only:
            self._build_cloud_only()
            return
        provider = self._settings.layer1_provider
        if provider not in _PROVIDERS:
            raise ValueError(
                f"unknown LAYER1_PROVIDER: {provider!r} (expected one of {', '.join(_PROVIDERS)})"
            )
        if provider == "huggingface":
            from .huggingface import HuggingFaceLanguageModel  # lazy: torch stack

            tokenizer = self._hf_tokenizer_factory(self._settings)
            observer: object = HuggingFaceLanguageModel(
                tokenizer=tokenizer,
                model=self._hf_model_factory(self._settings, self._settings.hf_observer_model),
                top_k=self._settings.hf_top_k,
                max_token_observed=self._settings.max_token_observed,
            )
            performer: object = HuggingFaceLanguageModel(
                tokenizer=tokenizer,
                model=self._hf_model_factory(self._settings, self._settings.hf_performer_model),
                top_k=self._settings.hf_top_k,
                max_token_observed=self._settings.max_token_observed,
            )
            self._client = None
        else:
            client = self._client_factory(self._settings)
            tokenizer = self._tokenizer_factory(self._settings)
            observer = OllamaLanguageModel(
                client=client,
                tokenizer=tokenizer,
                model_name=self._settings.observer_model,
                top_logprobs=self._settings.top_logprobs,
                max_token_observed=self._settings.max_token_observed,
            )
            performer = OllamaLanguageModel(
                client=client,
                tokenizer=tokenizer,
                model_name=self._settings.performer_model,
                top_logprobs=self._settings.top_logprobs,
                max_token_observed=self._settings.max_token_observed,
            )
            self._client = client
        from .huggingface.loading import resolve_device  # lazy: torch stack
        from .layer2 import DesklibDetectionMethod, DesklibTorchModel  # lazy: torch stack
        from ai_sniper.application.text_normalization import AsciiNormalizedMethod, normalize_to_ascii_punctuation

        device = resolve_device(self._settings.device)
        desklib_torch = DesklibTorchModel(
            module=self._desklib_model_factory(self._settings, self._settings.desklib_model),
            pad_token_id=DESKLIB_PAD_TOKEN_ID,
            device=device,
        )
        desklib_tokenizer = self._desklib_tokenizer_factory(self._settings)
        self._desklib_torch_model = desklib_torch
        self._desklib_tokenizer_obj = desklib_tokenizer
        desklib_inner = DesklibDetectionMethod(
            tokenizer=desklib_tokenizer,
            model=desklib_torch,
            window_tokens=self._settings.desklib_max_tokens,
            window_stride=self._settings.desklib_window_stride,
        )
        # Layer 2 always scores ASCII-normalized text; layer 1 keeps the raw
        # string (layer-3 stylometry reads the raw text unchanged).
        desklib: DetectionMethod = AsciiNormalizedMethod(desklib_inner)
        methods: list[tuple[str, DetectionMethod]] = [
            ("perplexity", PerplexityMethod(performer)),
            ("cross_perplexity", CrossPerplexityMethod(observer, performer)),
            (DEFAULT_METHOD_NAME, BinocularsMethod(observer, performer)),
            (LAYER2_DEFAULT_METHOD, desklib),
            # Layer 3 runs on the RAW text: stylometry itself measures em-dash
            # density, so normalization must never touch these inspectors.
            ("stylometry", StylometryMethod()),
        ]
        methods.extend(self._build_layer3_methods())
        self._observer = observer
        self._performer = performer
        self._tokenizer = tokenizer
        self._registry = InMemoryMethodRegistry(methods, default_name=DEFAULT_METHOD_NAME)

        weights = self._ensemble_loader(self._settings)
        ensemble_methods: dict[str, DetectionMethod] = {}
        for name in weights.feature_order:
            if name in ("llm_judge", "llm_judge_secondary") and not self._settings.enable_llm_judge:
                continue
            if name == "llm_judge_secondary" and not self._settings.ollama_judge_secondary_model:
                continue
            if name == "zerogpt" and not self._settings.enable_zerogpt:
                continue
            try:
                ensemble_methods[name] = self._registry.get(name)
            except UnknownMethodError as error:
                raise ValueError(
                    f"ensemble feature {name!r} has no registered method; "
                    f"registered methods: {self._registry.names()}"
                ) from error
        scorer = LogisticEnsembleScorer(
            bias=weights.bias,
            weights=weights.weights,
            feature_order=list(ensemble_methods),
        )
        scoring_lock = threading.Lock()
        self._ensemble_features = list(ensemble_methods)
        self._use_case = SerializedInspectUseCase(InspectTextUseCase(self._registry), lock=scoring_lock)
        self._ensemble_use_case = SerializedInspectUseCase(
            InspectEnsembleUseCase(ensemble_methods, scorer), lock=scoring_lock
        )

        # Layer 4: windowed document scorer (segment calibrator + doc model).
        self._document_use_case = None
        try:
            from .layer2.windowed_desklib import WindowedDesklibMethod  # lazy: torch stack

            try:
                segment_bias, segment_weight = load_segment_weights(self._settings.segment_calibration_path)
            except FileNotFoundError:
                print(
                    f"note: {self._settings.segment_calibration_path} not found - window probabilities "
                    "use the raw logit sigmoid until calibrate_segments.py is run",
                    flush=True,
                )
                segment_bias, segment_weight = 0.0, 1.0
            windowed = WindowedDesklibMethod(
                tokenizer=desklib_tokenizer,
                model=desklib_torch,
                segment_bias=segment_bias,
                segment_weight=segment_weight,
                window_words=self._settings.window_words,
                stride_words=self._settings.window_stride_words,
                normalizer=normalize_to_ascii_punctuation,
            )
            document_methods: dict[str, DetectionMethod] = {}
            for name in ("binoculars", "stylometry", "llm_judge", "llm_judge_secondary", "zerogpt"):
                try:
                    document_methods[name] = self._registry.get(name)
                except UnknownMethodError:
                    continue  # optional layer disabled - document model degrades gracefully
            try:
                document_weights = load_ensemble_weights(self._settings.document_weights_path)
            except FileNotFoundError:
                print(
                    f"note: {self._settings.document_weights_path} not found - the document model reuses "
                    "the legacy ensemble weights until calibrate is re-run for layer-4 features",
                    flush=True,
                )
                document_weights = weights
            document_scorer = LogisticEnsembleScorer(
                bias=document_weights.bias,
                weights=document_weights.weights,
                feature_order=list(document_weights.feature_order),
            )
            self._document_use_case = SerializedInspectUseCase(
                InspectDocumentUseCase(
                    windowed,
                    document_methods,
                    document_scorer,
                    share_review_threshold=self._settings.share_review_threshold,
                ),
                lock=scoring_lock,
            )
        except Exception as error:  # noqa: BLE001 - layer 4 must never break the classic endpoints
            print(f"note: layer-4 windowed scorer unavailable ({error}); classic ensemble remains", flush=True)
        self._build_observability()
        self._built = True

    def _build_layer3_methods(self) -> list[tuple[str, DetectionMethod]]:
        """Instantiate enabled Layer-3 inspectors (primary/secondary cloud judges + optional ZeroGPT)."""
        methods: list[tuple[str, DetectionMethod]] = []
        if self._settings.enable_llm_judge:
            from .layer3 import LlmJudgeInspector, VotingJudgeInspector  # lazy: httpx stack

            def _make_judge(model_name: str, votes: int) -> DetectionMethod:
                count = max(1, int(votes))
                delegates = [
                    LlmJudgeInspector(
                        client=self._judge_client_factory(self._settings),
                        model=model_name,
                    )
                    for _ in range(count)
                ]
                return VotingJudgeInspector(delegates) if len(delegates) > 1 else delegates[0]

            methods.append(
                (
                    "llm_judge",
                    _make_judge(self._settings.ollama_judge_model, self._settings.ollama_judge_votes),
                )
            )
            if self._settings.ollama_judge_secondary_model:
                methods.append(
                    (
                        "llm_judge_secondary",
                        _make_judge(
                            self._settings.ollama_judge_secondary_model,
                            self._settings.ollama_judge_secondary_votes,
                        ),
                    )
                )
        if self._settings.enable_zerogpt:
            if not self._settings.zerogpt_api_key:
                raise ValueError(
                    "ZERO_GPT_ENABLED=true but ZERO_GPT_API_KEY is not set; "
                    "either set the key or remove ZERO_GPT_ENABLED"
                )
            from .layer3 import ZeroGptInspector  # lazy: httpx stack

            methods.append(
                ("zerogpt", ZeroGptInspector(client=self._zerogpt_client_factory(self._settings)))
            )
        return methods

    def _build_cloud_only(self) -> None:
        """Lightweight bootstrap: cloud LLM judges only (no local PyTorch/HF/Desklib)."""
        methods: list[tuple[str, DetectionMethod]] = [
            ("stylometry", StylometryMethod()),
            *self._build_layer3_methods(),
        ]
        default_name = "llm_judge" if self._settings.enable_llm_judge else "stylometry"
        self._registry = InMemoryMethodRegistry(methods, default_name=default_name)

        document_methods: dict[str, DetectionMethod] = {}
        for name in ("llm_judge", "llm_judge_secondary", "stylometry", "zerogpt"):
            try:
                document_methods[name] = self._registry.get(name)
            except UnknownMethodError:
                continue

        document_weights = load_ensemble_weights(self._settings.document_weights_path)
        document_scorer = LogisticEnsembleScorer(
            bias=document_weights.bias,
            weights=document_weights.weights,
            feature_order=list(document_weights.feature_order),
        )
        self._ensemble_features = list(document_methods)
        self._use_case = InspectTextUseCase(self._registry)
        self._ensemble_use_case = InspectEnsembleUseCase(document_methods, document_scorer)
        self._document_use_case = InspectDocumentUseCase(
            None,
            document_methods,
            document_scorer,
            share_review_threshold=self._settings.share_review_threshold,
        )
        self._build_observability()
        self._built = True

    def _build_observability(self) -> None:
        try:
            weights_path = self._settings.document_weights_path
            if not Path(weights_path).exists():
                weights_path = None  # legacy ensemble fallback: sink factory resolves its own
            self._observability = self._observability_factory(self._settings, weights_path)
        except Exception as error:  # noqa: BLE001 - an observability failure must never block serve
            print(f"note: observability sink build failed ({error}); traces disabled", flush=True)
            self._observability = NoopObservationSink()

    # --- accessors ---------------------------------------------------------

    @property
    def built(self) -> bool:
        return self._built

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def client(self) -> object:
        return self._access("client", self._client)

    @property
    def observer(self) -> object:
        return self._access("observer", self._observer)

    @property
    def performer(self) -> object:
        return self._access("performer", self._performer)

    @property
    def registry(self) -> MethodRegistry:
        return self._access("registry", self._registry)  # type: ignore[return-value]

    @property
    def tokenizer(self) -> object:
        return self._access("tokenizer", self._tokenizer)

    @property
    def use_case(self) -> InspectTextUseCase:
        return self._access("use case", self._use_case)

    @property
    def ensemble_use_case(self) -> InspectEnsembleUseCase:
        return self._access("ensemble use case", self._ensemble_use_case)

    @property
    def document_use_case(self) -> InspectDocumentUseCase:
        return self._access("document use case (layer 4)", self._document_use_case)

    @property
    def desklib_scoring_parts(self) -> tuple[object, object]:
        """(desklib tokenizer, DesklibTorchModel) for windowed scoring callers."""
        tokenizer = self._access("desklib tokenizer", self._desklib_tokenizer_obj)
        torch_model = self._access("desklib torch model", self._desklib_torch_model)
        return tokenizer, torch_model

    @property
    def ensemble_features(self) -> list[str]:
        if not self._built:
            raise RuntimeError("container is not built yet; call build() before accessing the ensemble features")
        return list(self._ensemble_features)

    @property
    def observability(self):
        return self._access("observability sink", self._observability)

    def _access(self, name: str, value: object | None) -> object | None:
        if not self._built or value is None:
            raise RuntimeError(f"container is not built yet; call build() before accessing the {name}")
        return value

    # --- defaults ----------------------------------------------------------

    @staticmethod
    def _default_client_factory(settings: Settings) -> object:
        return OllamaClient(
            base_url=settings.ollama_base_url,
            keep_alive=settings.keep_alive,
            timeout_s=settings.request_timeout_s,
        )

    @staticmethod
    def _default_tokenizer_factory(settings: Settings) -> object:
        return load_local_tokenizer(settings.hf_tokenizer_repo, cache_dir=settings.hf_cache_dir)

    @staticmethod
    def _default_hf_model_factory(settings: Settings, repo_id: str) -> object:
        from .huggingface import load_causal_lm, resolve_device

        return load_causal_lm(
            repo_id,
            device=resolve_device(settings.device),
            load_in_4bit=settings.load_in_4bit,
            cache_dir=settings.hf_cache_dir,
        )

    @staticmethod
    def _default_hf_tokenizer_factory(settings: Settings) -> object:
        from .huggingface import load_hf_tokenizer

        return load_hf_tokenizer(settings.hf_observer_model, cache_dir=settings.hf_cache_dir)

    @staticmethod
    def _default_desklib_model_factory(settings: Settings, repo_id: str) -> object:
        from .huggingface.loading import resolve_device
        from .layer2 import load_desklib_model

        return load_desklib_model(
            repo_id or settings.desklib_model,
            device=resolve_device(settings.device),
            cache_dir=settings.hf_cache_dir,
        )

    @staticmethod
    def _default_desklib_tokenizer_factory(settings: Settings) -> object:
        from .layer2 import load_desklib_tokenizer

        return load_desklib_tokenizer(settings.desklib_model, cache_dir=settings.hf_cache_dir)

    @staticmethod
    def _default_ensemble_loader(settings: Settings) -> EnsembleWeights:
        return load_ensemble_weights(settings.ensemble_weights_path)

    @staticmethod
    def _default_observability_factory(settings: Settings, weights_path: str | None) -> object:
        from .observability import build_observability_sink

        return build_observability_sink(settings, weights_path=weights_path)

    @staticmethod
    def _default_judge_client_factory(settings: Settings) -> object:
        return OllamaClient(
            base_url=settings.ollama_base_url,
            keep_alive=settings.keep_alive,
            timeout_s=settings.request_timeout_s,
        )

    @staticmethod
    def _default_zerogpt_client_factory(settings: Settings) -> object:
        from .layer3 import ZeroGptClient

        return ZeroGptClient(
            api_key=settings.zerogpt_api_key or "",
            base_url=settings.zerogpt_url,
            timeout_s=settings.zerogpt_timeout_s,
        )
