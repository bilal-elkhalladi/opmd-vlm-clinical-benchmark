"""Deterministic multimodal VLM evaluation engine for oral mucosal lesions."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from schemas import ClinicalAssessment, EvaluationMode, EvaluationRecord, UsageMetrics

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

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504, 529}
_RETRYABLE_CLASS_NAMES = {
    "RateLimitError",
    "APITimeoutError",
    "APIConnectionError",
    "InternalServerError",
}


@dataclass(frozen=True)
class RetryConfig:
    """Exponential backoff configuration for transient API failures."""

    max_retries: int = 3
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    jitter_s: float = 0.25


@dataclass(frozen=True)
class ManifestCase:
    """Single de-identified benchmark case loaded from a CSV or JSONL manifest."""

    case_id: str
    image_path: Path
    clinical_context: str | None = None


class RateLimiter:
    """Thread-safe minimum-interval rate limiter for concurrent API requests."""

    def __init__(self, requests_per_minute: float | None = None) -> None:
        self._min_interval_s = (
            60.0 / requests_per_minute if requests_per_minute and requests_per_minute > 0 else 0.0
        )
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self._min_interval_s <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next_allowed - now)
            scheduled = max(now, self._next_allowed)
            self._next_allowed = scheduled + self._min_interval_s
        if sleep_for > 0.0:
            time.sleep(sleep_for)


def encode_image(image_path: Path) -> str:
    """Base64-encode an image file from disk."""
    return base64.standard_b64encode(Path(image_path).read_bytes()).decode("utf-8")


def compute_file_sha256(image_path: Path) -> str:
    """Compute SHA-256 hex digest of an image file for auditability."""
    return hashlib.sha256(Path(image_path).read_bytes()).hexdigest()


def infer_media_type(image_path: Path) -> str:
    """Infer an Anthropic-supported image media type from file extension."""
    return _MEDIA_TYPE_MAP.get(Path(image_path).suffix.lower(), "image/jpeg")


def prepare_image_payload(
    image_path: Path,
    max_dimension: int | None = None,
) -> tuple[str, str, str]:
    """Return ``(base64_data, media_type, sha256)``, optionally downscaling via Pillow."""
    path = Path(image_path)
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    media_type = infer_media_type(path)

    if max_dimension is not None and max_dimension > 0:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw_bytes)) as img:
                if max(img.size) > max_dimension:
                    img_copy = img.copy()
                    img_copy.thumbnail((max_dimension, max_dimension))
                    buf = io.BytesIO()
                    fmt = "PNG" if media_type == "image/png" else "WEBP" if media_type == "image/webp" else "JPEG"
                    if fmt == "JPEG" and img_copy.mode not in ("RGB", "L"):
                        img_copy = img_copy.convert("RGB")
                    img_copy.save(buf, format=fmt)
                    raw_bytes = buf.getvalue()
        except ImportError:
            pass

    return base64.standard_b64encode(raw_bytes).decode("utf-8"), media_type, sha256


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


def _extract_usage(response: Any) -> UsageMetrics | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return UsageMetrics(
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        cache_creation_input_tokens=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
        cache_read_input_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
    )


def _is_retryable_exception(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if type(exc).__name__ in _RETRYABLE_CLASS_NAMES:
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in _RETRYABLE_STATUS_CODES:
        return True
    return False


def _call_with_retry(
    fn: Any,
    retry_config: RetryConfig,
    rate_limiter: RateLimiter | None = None,
) -> tuple[Any, int]:
    """Execute ``fn()`` with rate limiting and exponential backoff on transient failures."""
    attempt = 0
    while True:
        attempt += 1
        if rate_limiter is not None:
            rate_limiter.wait()
        try:
            return fn(), attempt
        except Exception as exc:
            if attempt > retry_config.max_retries or not _is_retryable_exception(exc):
                raise
            delay = min(retry_config.max_delay_s, retry_config.base_delay_s * (2 ** (attempt - 1)))
            jitter = random.uniform(0.0, retry_config.jitter_s)
            time.sleep(delay + jitter)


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
    run_index: int = 0,
    use_prompt_cache: bool = True,
    max_dimension: int | None = None,
    retry_config: RetryConfig | None = None,
    rate_limiter: RateLimiter | None = None,
) -> EvaluationRecord:
    """Run deterministic VLM inference with caching, retries, and full provenance."""
    image_path = Path(image_path)
    mode: EvaluationMode = "image_plus_context" if clinical_context else "image_only"
    user_text = "Classify this oral mucosal lesion."
    if clinical_context:
        user_text += f"\nStructured clinical context: {clinical_context}"

    b64_data, media_type, image_sha256 = prepare_image_payload(image_path, max_dimension=max_dimension)
    system_payload: Any = (
        [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
        if use_prompt_cache
        else SYSTEM_PROMPT
    )

    active_client = client if client is not None else _build_anthropic_client()
    active_retry = retry_config if retry_config is not None else RetryConfig()

    def _invoke() -> Any:
        return active_client.messages.create(
            model=model,
            max_tokens=512,
            temperature=0,
            system=system_payload,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64_data,
                            },
                        },
                        {"type": "text", "text": user_text},
                    ],
                }
            ],
        )

    t0 = time.perf_counter()
    response, attempts = _call_with_retry(_invoke, retry_config=active_retry, rate_limiter=rate_limiter)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    raw_text = _extract_response_text(response)
    usage = _extract_usage(response)
    stop_reason = getattr(response, "stop_reason", None)
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    if stop_reason == "refusal":
        return EvaluationRecord(
            case_id=case_id,
            model=model,
            mode=mode,
            run_index=run_index,
            image_sha256=image_sha256,
            refusal=True,
            raw_response=raw_text,
            latency_ms=latency_ms,
            usage=usage,
            attempts=attempts,
            timestamp_utc=timestamp_utc,
        )

    try:
        assessment = parse_assessment(raw_text)
        return EvaluationRecord(
            case_id=case_id,
            model=model,
            mode=mode,
            run_index=run_index,
            image_sha256=image_sha256,
            assessment=assessment,
            refusal=False,
            raw_response=raw_text,
            latency_ms=latency_ms,
            usage=usage,
            attempts=attempts,
            timestamp_utc=timestamp_utc,
        )
    except (json.JSONDecodeError, ValidationError) as exc:
        is_refusal = _looks_like_refusal(raw_text)
        return EvaluationRecord(
            case_id=case_id,
            model=model,
            mode=mode,
            run_index=run_index,
            image_sha256=image_sha256,
            refusal=is_refusal,
            parse_error=None if is_refusal else f"{type(exc).__name__}: {exc}",
            raw_response=raw_text,
            latency_ms=latency_ms,
            usage=usage,
            attempts=attempts,
            timestamp_utc=timestamp_utc,
        )


def load_manifest(manifest_path: Path) -> list[ManifestCase]:
    """Load de-identified evaluation cases from a CSV or JSONL manifest."""
    path = Path(manifest_path)
    cases: list[ManifestCase] = []
    if path.suffix.lower() == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cases.append(
                ManifestCase(
                    case_id=str(row["case_id"]),
                    image_path=Path(row["image_path"]),
                    clinical_context=row.get("clinical_context") or None,
                )
            )
        return cases

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            ctx = row.get("clinical_context")
            cases.append(
                ManifestCase(
                    case_id=str(row["case_id"]),
                    image_path=Path(row["image_path"]),
                    clinical_context=ctx.strip() if isinstance(ctx, str) and ctx.strip() else None,
                )
            )
    return cases


def load_completed_keys(output_jsonl: Path) -> set[tuple[str, str, str, int]]:
    """Return ``(case_id, model, mode, run_index)`` keys already saved in ``output_jsonl``."""
    path = Path(output_jsonl)
    completed: set[tuple[str, str, str, int]] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                completed.add(
                    (
                        str(row["case_id"]),
                        str(row["model"]),
                        str(row["mode"]),
                        int(row.get("run_index", 0)),
                    )
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return completed


def run_batch_evaluation(
    cases: list[ManifestCase],
    output_jsonl: Path,
    model: str = "claude-sonnet-4-5",
    mode: Literal["image_only", "image_plus_context", "both"] = "image_only",
    repeats: int = 1,
    max_workers: int = 4,
    requests_per_minute: float | None = None,
    resume: bool = True,
    use_prompt_cache: bool = True,
    max_dimension: int | None = None,
    retry_config: RetryConfig | None = None,
    client: Any | None = None,
) -> list[EvaluationRecord]:
    """Run concurrent, rate-limited, resumable VLM evaluation with atomic JSONL checkpointing."""
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed = load_completed_keys(output_path) if resume else set()
    tasks: list[tuple[ManifestCase, EvaluationMode, int]] = []

    for case in cases:
        eval_modes: list[EvaluationMode] = []
        if mode in ("image_only", "both"):
            eval_modes.append("image_only")
        if mode in ("image_plus_context", "both") and case.clinical_context:
            eval_modes.append("image_plus_context")

        for eval_mode in eval_modes:
            for run_idx in range(repeats):
                if (case.case_id, model, eval_mode, run_idx) not in completed:
                    tasks.append((case, eval_mode, run_idx))

    if not tasks:
        return []

    active_client = client if client is not None else _build_anthropic_client()
    active_retry = retry_config if retry_config is not None else RetryConfig()
    limiter = RateLimiter(requests_per_minute=requests_per_minute)
    write_lock = threading.Lock()
    new_records: list[EvaluationRecord] = []

    def _run_one(task: tuple[ManifestCase, EvaluationMode, int]) -> EvaluationRecord:
        case, eval_mode, run_idx = task
        ctx = case.clinical_context if eval_mode == "image_plus_context" else None
        record = evaluate_lesion_record(
            case_id=case.case_id,
            image_path=case.image_path,
            clinical_context=ctx,
            model=model,
            client=active_client,
            run_index=run_idx,
            use_prompt_cache=use_prompt_cache,
            max_dimension=max_dimension,
            retry_config=active_retry,
            rate_limiter=limiter,
        )
        line = record.model_dump_json() + "\n"
        with write_lock:
            with output_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
        return record

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [pool.submit(_run_one, task) for task in tasks]
        for fut in as_completed(futures):
            new_records.append(fut.result())

    return new_records


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic VLM evaluation engine for oral mucosal lesion triage."
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to a single intraoral image.")
    parser.add_argument("--manifest", type=Path, default=None, help="CSV or JSONL manifest for batch evaluation.")
    parser.add_argument("--output", type=Path, default=Path("results/predictions.jsonl"), help="Output JSONL path.")
    parser.add_argument("--context", type=str, default=None, help="Optional structured clinical context.")
    parser.add_argument("--model", type=str, default="claude-sonnet-4-5", help="Anthropic model identifier.")
    parser.add_argument("--case-id", type=str, default="case-001", help="De-identified case identifier.")
    parser.add_argument(
        "--mode",
        choices=("image_only", "image_plus_context", "both"),
        default="image_only",
        help="Ablation mode for batch evaluation.",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Number of repeated runs per case/mode.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker threads for batch mode.")
    parser.add_argument("--rpm", type=float, default=None, help="Optional requests-per-minute rate limit.")
    parser.add_argument("--no-resume", action="store_true", help="Disable resuming from existing output JSONL.")
    parser.add_argument("--no-cache", action="store_true", help="Disable Anthropic ephemeral prompt caching.")
    parser.add_argument("--max-dim", type=int, default=None, help="Optional max image dimension (requires Pillow).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate image/manifest encoding and print request metadata without calling the API.",
    )
    return parser


def main() -> None:
    args = _build_cli_parser().parse_args()
    if args.manifest is not None:
        cases = load_manifest(args.manifest)
        if args.dry_run:
            preview = {
                "dry_run": True,
                "n_cases": len(cases),
                "model": args.model,
                "mode": args.mode,
                "repeats": args.repeats,
                "workers": args.workers,
                "prompt_cache": not args.no_cache,
                "output_jsonl": str(args.output),
            }
            print(json.dumps(preview, indent=2))
            return

        records = run_batch_evaluation(
            cases=cases,
            output_jsonl=args.output,
            model=args.model,
            mode=args.mode,
            repeats=args.repeats,
            max_workers=args.workers,
            requests_per_minute=args.rpm,
            resume=not args.no_resume,
            use_prompt_cache=not args.no_cache,
            max_dimension=args.max_dim,
        )
        print(json.dumps({"newly_evaluated": len(records), "output_jsonl": str(args.output)}, indent=2))
        return

    if args.image is None:
        raise SystemExit("Provide either --image <path> or --manifest <csv/jsonl>.")

    if args.dry_run:
        b64_data, media_type, sha256 = prepare_image_payload(args.image, max_dimension=args.max_dim)
        preview = {
            "dry_run": True,
            "case_id": args.case_id,
            "model": args.model,
            "mode": "image_plus_context" if args.context else "image_only",
            "media_type": media_type,
            "image_sha256": sha256,
            "base64_length": len(b64_data),
            "prompt_cache": not args.no_cache,
            "temperature": 0,
        }
        print(json.dumps(preview, indent=2))
        return

    record = evaluate_lesion_record(
        case_id=args.case_id,
        image_path=args.image,
        clinical_context=args.context,
        model=args.model,
        use_prompt_cache=not args.no_cache,
        max_dimension=args.max_dim,
    )
    print(record.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
