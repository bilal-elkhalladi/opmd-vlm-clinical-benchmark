import base64
import json
import os
from pathlib import Path
from dotenv import load_dotenv
import anthropic

load_dotenv()

SYSTEM_PROMPT = (
    "You are an oral medicine clinical decision-support research assistant. "
    "Analyze the intraoral photograph strictly for academic diagnostic benchmarking. "
    "Return valid JSON only with keys: primary_hypothesis, differential_diagnoses, "
    "malignancy_risk_level (low|intermediate|high), biopsy_indicated (bool), confidence_score (0-1)."
)


def encode_image(image_path: Path) -> str:
    return base64.standard_b64encode(image_path.read_bytes()).decode("utf-8")


def evaluate_lesion(image_path: Path, clinical_context: str | None = None, model: str = "claude-sonnet-4-5") -> dict:
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    user_text = "Classify this oral mucosal lesion."
    if clinical_context:
        user_text += f"\nStructured clinical context: {clinical_context}"

    response = client.messages.create(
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
                            "media_type": "image/jpeg",
                            "data": encode_image(image_path),
                        },
                    },
                    {"type": "text", "text": user_text},
                ],
            }
        ],
    )
    return json.loads(response.content[0].text)
