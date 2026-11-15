"""Layer-1 HTTP routes.

Controllers are pass-through only: bind the request DTO, delegate to the
application use case (or the registry port for listings) and map the result
to a response DTO.
"""

from fastapi import APIRouter, Request

from ai_sniper.application import EnsembleResult, InspectResult

from .schemas import EnsembleRequest, EnsembleResponse, InspectRequest, InspectResponse, MethodsResponse

LAYER2_DEFAULT_METHOD = "desklib"

layer1_router = APIRouter()
layer2_router = APIRouter()
ensemble_router = APIRouter()


@layer1_router.post("/inspect", response_model=InspectResponse)
def inspect(payload: InspectRequest, request: Request) -> InspectResponse:
    result: InspectResult = request.app.state.container.use_case.execute(payload.text, payload.method)
    return InspectResponse(method=result.method, score=result.score)


@layer1_router.get("/methods", response_model=MethodsResponse)
def list_methods(request: Request) -> MethodsResponse:
    registry = request.app.state.container.registry
    return MethodsResponse(methods=registry.names(), default=registry.default_name())


@layer2_router.post("/inspect", response_model=InspectResponse)
def inspect_layer2(payload: InspectRequest, request: Request) -> InspectResponse:
    method = payload.method or LAYER2_DEFAULT_METHOD
    result: InspectResult = request.app.state.container.use_case.execute(payload.text, method)
    return InspectResponse(method=result.method, score=result.score)


@ensemble_router.post("/inspect", response_model=EnsembleResponse)
def inspect_ensemble(payload: EnsembleRequest, request: Request) -> EnsembleResponse:
    container = request.app.state.container
    document_use_case = getattr(container, "document_use_case", None)
    if document_use_case is not None:
        try:
            result = document_use_case.execute(payload.text)
            return EnsembleResponse(
                ai_likelihood=result.ai_likelihood,
                verdict=result.verdict,
                layer_scores=result.layer_scores,
                estimated_ai_share=result.estimated_ai_share,
                sentence_scores=result.sentence_scores,
                window_config=result.window_config,
                review_policy=result.review_policy,
            )
        except RuntimeError:
            pass  # layer 4 unavailable - fall through to the classic ensemble
    result: EnsembleResult = container.ensemble_use_case.execute(payload.text)
    return EnsembleResponse(
        ai_likelihood=result.ai_likelihood,
        verdict=result.verdict,
        layer_scores=result.layer_scores,
    )
