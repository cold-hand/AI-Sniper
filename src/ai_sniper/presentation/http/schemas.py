"""Request/response DTOs for the detection API."""

from pydantic import BaseModel


class InspectRequest(BaseModel):
    text: str
    method: str | None = None


class InspectResponse(BaseModel):
    method: str
    score: float


class MethodsResponse(BaseModel):
    methods: list[str]
    default: str


class EnsembleRequest(BaseModel):
    text: str


class EnsembleResponse(BaseModel):
    ai_likelihood: float
    verdict: str
    layer_scores: dict[str, float]
    estimated_ai_share: float | None = None
    sentence_scores: list[dict] | None = None
    window_config: dict | None = None
    review_policy: dict | None = None
    judge_reasoning: str | None = None
