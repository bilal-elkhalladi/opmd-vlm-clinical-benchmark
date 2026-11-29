"""Deterministic multimodal VLM evaluation pipeline for oral mucosal lesions."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from schemas import ClinicalAssessment, EvaluationMode, EvaluationRecord

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

SYSTEM_PROMPT = (
    "You are an oral medicine clinical decision-support research assistant. "
    "Analyze the intraoral photograph strictly for academic diagnostic benchmarking. "
    "Return valid JSON only with keys: primary_hypothesis, differential_diagnoses, "
    "malignancy_risk_level (low|intermediate|high), biopsy_indicated (bool), confidence_score (0-1)."
)

_MEDIA_TYPE_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

_REFUSAL_MARKERS = (
    "i cannot",
    "i can't",
    "i am unable to",
    "i'm unable to",
    "unable to provide medical",
    "cannot provide a medical diagnosis",
    "cannot diagnose",
)


def encode_image(image_path: Path) -> str:
    """Base64-encode an image file from disk."""
    return base64.standard_b64encode(Path(image_path).read_bytes()).decode("utf-8")


def infer_media_type(image_path: Path) -> str:
    """Infer an Anthropic-supported image media type from file extension."""
    return _MEDIA_TYPE_MAP.get(Path(image_path).suffix.lower(), "image/jpeg")


def strip_markdown_fences(text: str) -> str:
    """Remove optional Markdown code fences around a JSON payload."""
    stripped = text.strip()
    match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return stripped


def parse_assessment(raw_text: str) -> ClinicalAssessment:
    """Parse and validate a raw VLM string into a ClinicalAssessment schema."""
    cleaned = strip_markdown_fences(raw_text)
    payload = json.loads(cleaned)
    return ClinicalAssessment.model_validate(payload)


def _looks_like_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def _build_anthropic_client() -> Any:
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
    return anthropic.Anthropic(api_key=api_key)


def _extract_response_text(response: Any) -> str:
    parts: list[str] = []
    for block in getattr(response, "content", []) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts).strip()


def evaluate_lesion(
    image_path: Path,
    clinical_context: str | None = None,
    model: str = "claude-sonnet-4-5",
) -> dict[str, Any]:
    """Evaluate a single lesion image and return the validated assessment dict."""
    record = evaluate_lesion_record(
        case_id=Path(image_path).stem,
        image_path=image_path,
        clinical_context=clinical_context,
        model=model,
    )
    if record.assessment is None:
        raise ValueError(record.parse_error or "Model refused or returned invalid JSON.")
    return record.assessment.model_dump()


def evaluate_lesion_record(
    case_id: str,
    image_path: Path,
    clinical_context: str | None = None,
    model: str = "claude-sonnet-4-5",
    client: Any | None = None,
) -> EvaluationRecord:
    """Run deterministic VLM inference and return a full EvaluationRecord."""
    image_path = Path(image_path)
    mode: EvaluationMode = "image_plus_context" if clinical_context else "image_only"
    user_text = "Classify this oral mucosal lesion."
    if clinical_context:
        user_text += f"\nStructured clinical context: {clinical_context}"

    active_client = client if client is not None else _build_anthropic_client()
    t0 = time.perf_counter()
    response = active_client.messages.create(
        model=model,
        max_tokens=512,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": infer_media_type(image_path),
                            "data": encode_image(image_path),
                        },
                    },
                    {"type": "text", "text": user_text},
                ],
            }
        ],
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    raw_text = _extract_response_text(response)
    stop_reason = getattr(response, "stop_reason", None)

    if stop_reason == "refusal":
        return EvaluationRecord(
            case_id=case_id,
            model=model,
            mode=mode,
            refusal=True,
            raw_response=raw_text,
            latency_ms=latency_ms,
        )

    try:
        assessment = parse_assessment(raw_text)
        return EvaluationRecord(
            case_id=case_id,
            model=model,
            mode=mode,
            assessment=assessment,
            refusal=False,
            raw_response=raw_text,
            latency_ms=latency_ms,
        )
    except (json.JSONDecodeError, ValidationError) as exc:
        is_refusal = _looks_like_refusal(raw_text)
        return EvaluationRecord(
            case_id=case_id,
            model=model,
            mode=mode,
            refusal=is_refusal,
            parse_error=None if is_refusal else f"{type(exc).__name__}: {exc}",
            raw_response=raw_text,
            latency_ms=latency_ms,
        )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic VLM evaluation for oral mucosal lesion triage."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to intraoral image.")
    parser.add_argument("--context", type=str, default=None, help="Optional structured clinical context.")
    parser.add_argument("--model", type=str, default="claude-sonnet-4-5", help="Anthropic model identifier.")
    parser.add_argument("--case-id", type=str, default="case-001", help="De-identified case identifier.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate image encoding and print request metadata without calling the API.",
    )
    return parser


def main() -> None:
    args = _build_cli_parser().parse_args()
    if args.dry_run:
        encoded = encode_image(args.image)
        preview = {
            "dry_run": True,
            "case_id": args.case_id,
            "model": args.model,
            "mode": "image_plus_context" if args.context else "image_only",
            "media_type": infer_media_type(args.image),
            "base64_length": len(encoded),
            "temperature": 0,
        }
        print(json.dumps(preview, indent=2))
        return

    record = evaluate_lesion_record(
        case_id=args.case_id,
        image_path=args.image,
        clinical_context=args.context,
        model=args.model,
    )
    print(record.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
