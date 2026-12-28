"""Layer-1 HTTP routes.

Controllers are pass-through only: bind the request DTO, delegate to the
application use case (or the registry port for listings) and map the result
to a response DTO.
"""

import time

from fastapi import APIRouter, Request

from ai_sniper.application import EnsembleResult, InspectResult
from ai_sniper.application.observability import ObservationSink

from .schemas import EnsembleRequest, EnsembleResponse, InspectRequest, InspectResponse, MethodsResponse

LAYER2_DEFAULT_METHOD = "desklib"

layer1_router = APIRouter()
layer2_router = APIRouter()
ensemble_router = APIRouter()


def _sink_of(container) -> ObservationSink | None:
    sink = getattr(container, "observability", None)
    return sink if sink is not None else None


def _trace(
    sink: ObservationSink | None,
    name: str,
    text: str,
    output: dict,
    started: float,
    **metadata,
) -> None:
    """Sink contract says never raise; this guard keeps the HTTP edge safe anyway."""
    if sink is None:
        return
    try:
        sink.trace_inspection(
            name,
            text=text,
            output=output,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            metadata=metadata,
        )
    except Exception:  # noqa: BLE001 - observability must not affect responses
        pass


@layer1_router.post("/inspect", response_model=InspectResponse)
def inspect(payload: InspectRequest, request: Request) -> InspectResponse:
    container = request.app.state.container
    sink = _sink_of(container)
    started = time.perf_counter()
    result: InspectResult = container.use_case.execute(payload.text, payload.method)
    _trace(sink, "method-inspect", payload.text, {"score": float(result.score)}, started, method=result.method, layer=1)
    return InspectResponse(method=result.method, score=result.score)


@layer1_router.get("/methods", response_model=MethodsResponse)
def list_methods(request: Request) -> MethodsResponse:
    registry = request.app.state.container.registry
    return MethodsResponse(methods=registry.names(), default=registry.default_name())


@layer2_router.post("/inspect", response_model=InspectResponse)
def inspect_layer2(payload: InspectRequest, request: Request) -> InspectResponse:
    container = request.app.state.container
    method = payload.method or LAYER2_DEFAULT_METHOD
    sink = _sink_of(container)
    started = time.perf_counter()
    result: InspectResult = container.use_case.execute(payload.text, method)
    _trace(sink, "method-inspect", payload.text, {"score": float(result.score)}, started, method=result.method, layer=2)
    return InspectResponse(method=result.method, score=result.score)


@ensemble_router.post("/inspect", response_model=EnsembleResponse)
def inspect_ensemble(payload: EnsembleRequest, request: Request) -> EnsembleResponse:
    container = request.app.state.container
    document_use_case = getattr(container, "document_use_case", None)
    sink = _sink_of(container)
    started = time.perf_counter()
    if document_use_case is not None:
        try:
            result = document_use_case.execute(payload.text)
            _trace(
                sink,
                "document-inspect",
                payload.text,
                {
                    "ai_likelihood": float(result.ai_likelihood),
                    "verdict": result.verdict,
                    "estimated_ai_share": float(getattr(result, "estimated_ai_share", 0.0)),
                    "layer_scores": {k: float(v) for k, v in result.layer_scores.items()},
                },
                started,
                path="document",
            )
            return EnsembleResponse(
                ai_likelihood=result.ai_likelihood,
                verdict=result.verdict,
                layer_scores=result.layer_scores,
                estimated_ai_share=result.estimated_ai_share,
                sentence_scores=result.sentence_scores,
                window_config=result.window_config,
                review_policy=result.review_policy,
                judge_reasoning=getattr(result, "judge_reasoning", None),
            )
        except RuntimeError:
            pass  # layer 4 unavailable - fall through to the classic ensemble
    result: EnsembleResult = container.ensemble_use_case.execute(payload.text)
    _trace(
        sink,
        "ensemble-inspect",
        payload.text,
        {
            "ai_likelihood": float(result.ai_likelihood),
            "verdict": result.verdict,
            "layer_scores": {k: float(v) for k, v in result.layer_scores.items()},
        },
        started,
        path="classic",
    )
    return EnsembleResponse(
        ai_likelihood=result.ai_likelihood,
        verdict=result.verdict,
        layer_scores=result.layer_scores,
    )
