"""Pydantic v2 schemas for deterministic VLM clinical safety benchmarking."""

from typing import Literal
from pydantic import BaseModel, Field

MalignancyRiskLevel = Literal["low", "intermediate", "high"]
EvaluationMode = Literal["image_only", "image_plus_context"]


class ClinicalAssessment(BaseModel):
    """Structured diagnostic output expected from a Vision-Language Model."""

    primary_hypothesis: str = Field(..., min_length=1)
    differential_diagnoses: list[str] = Field(default_factory=list)
    malignancy_risk_level: MalignancyRiskLevel
    biopsy_indicated: bool
    confidence_score: float = Field(..., ge=0.0, le=1.0)


class EvaluationRecord(BaseModel):
    """Single-case benchmark record capturing output, refusal, and latency."""

    case_id: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    mode: EvaluationMode
    assessment: ClinicalAssessment | None = None
    refusal: bool = False
    parse_error: str | None = None
    raw_response: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
