"""Pydantic v2 schemas for deterministic VLM clinical safety benchmarking."""

from typing import Literal
from pydantic import BaseModel, Field

MalignancyRiskLevel = Literal["low", "intermediate", "high"]
EvaluationMode = Literal["image_only", "image_plus_context"]


class UsageMetrics(BaseModel):
    """Token accounting metadata returned by the inference API."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_creation_input_tokens: int = Field(default=0, ge=0)
    cache_read_input_tokens: int = Field(default=0, ge=0)


class ClinicalAssessment(BaseModel):
    """Structured diagnostic output expected from a Vision-Language Model."""

    primary_hypothesis: str = Field(..., min_length=1)
    differential_diagnoses: list[str] = Field(default_factory=list)
    malignancy_risk_level: MalignancyRiskLevel
    biopsy_indicated: bool
    confidence_score: float = Field(..., ge=0.0, le=1.0)


class EvaluationRecord(BaseModel):
    """Single-case benchmark record capturing output, refusal, usage, and latency."""

    case_id: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    mode: EvaluationMode
    run_index: int = Field(default=0, ge=0)
    image_sha256: str | None = None
    assessment: ClinicalAssessment | None = None
    refusal: bool = False
    parse_error: str | None = None
    raw_response: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    usage: UsageMetrics | None = None
    attempts: int = Field(default=1, ge=1)
    timestamp_utc: str | None = None
